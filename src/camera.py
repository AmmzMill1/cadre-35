"""OpenCV device acquisition and ownership."""

import logging
import math

import cv2
from numpy import ndarray

from config import CameraSettings

BACKENDS = {"auto": cv2.CAP_ANY, "msmf": cv2.CAP_MSMF, "dshow": cv2.CAP_DSHOW}


def orient_camera_frame(frame: ndarray, *, flip_horizontal: bool) -> None:
    """Put the capture buffer in preview coordinates before tracking or drawing."""
    if flip_horizontal:
        cv2.flip(frame, 1, dst=frame)


class CameraError(RuntimeError):
    """An actionable webcam startup or capture failure."""


class Camera:
    def __init__(self, settings: CameraSettings) -> None:
        self.settings = settings
        self._capture: cv2.VideoCapture | None = None
        self.backend = settings.backend

    def __enter__(self) -> "Camera":
        settings = self.settings
        failure = (
            f"Could not open camera {settings.index} with backend {settings.backend}. "
            "Check Windows camera access, close other camera apps, or try another camera index or backend."
        )
        try:
            self._capture = cv2.VideoCapture()
            if not self._capture.open(settings.index, BACKENDS[settings.backend]):
                raise CameraError(failure)
            self.backend = self._capture.getBackendName()
            for prop, value, label in (
                (cv2.CAP_PROP_FRAME_WIDTH, settings.width, "width"),
                (cv2.CAP_PROP_FRAME_HEIGHT, settings.height, "height"),
                (cv2.CAP_PROP_FPS, settings.fps, "FPS"),
            ):
                try:
                    accepted = self._capture.set(prop, value)
                except cv2.error:
                    accepted = False
                if not accepted:
                    logging.info("Camera backend %s did not accept requested %s %s; using the available mode.",
                                 self.backend, label, value)
        except cv2.error as error:
            self.close()
            raise CameraError(failure) from error
        except BaseException:
            self.close()
            raise
        return self

    def read(self) -> ndarray:
        if self._capture is None:
            raise CameraError("The webcam is not open.")
        try:
            received, frame = self._capture.read()
        except cv2.error as error:
            raise self._read_failure() from error
        if not received or frame is None or not frame.size:
            raise self._read_failure()
        return frame

    def _read_failure(self) -> CameraError:
        return CameraError(
            f"Camera {self.settings.index} stopped supplying frames. "
            "Check the connection and camera permissions, then restart CADRE / 35."
        )

    def read_buffer_size(self) -> float | None:
        return self._read_positive_property(cv2.CAP_PROP_BUFFERSIZE)

    def read_driver_fps(self) -> float | None:
        return self._read_positive_property(cv2.CAP_PROP_FPS)

    def _read_positive_property(self, prop: int) -> float | None:
        if self._capture is None:
            return None
        try:
            value = self._capture.get(prop)
        except cv2.error:
            return None
        return value if math.isfinite(value) and value > 0 else None

    def close(self) -> None:
        capture, self._capture = self._capture, None
        if capture is not None:
            try:
                capture.release()
            except cv2.error:
                logging.exception("OpenCV reported an error while releasing the camera.")

    def __exit__(self, *_exception: object) -> None:
        self.close()
