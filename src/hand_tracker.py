"""MediaPipe VIDEO tracking in the oriented camera frame's coordinates."""

from collections.abc import Callable
from dataclasses import dataclass
import logging
from math import floor, isfinite
from pathlib import Path
from time import perf_counter

import cv2
import mediapipe as mp
from numpy import ndarray

import config

Point3 = tuple[float, float, float]
Pixel = tuple[int, int]
LANDMARK_COUNT = 21
FINGERTIPS = frozenset((4, 8, 12, 16, 20))
HAND_CONNECTIONS = tuple(
    (link.start, link.end) for link in mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
)


class HandTrackingError(RuntimeError):
    """An actionable tracking failure."""


@dataclass(frozen=True, slots=True)
class TrackedHand:
    normalized: tuple[Point3, ...]
    pixels: tuple[Pixel, ...]
    world: tuple[Point3, ...] | None
    handedness: str | None  # Raw MediaPipe label.
    handedness_score: float | None

    def anatomical_handedness(self, *, swap: bool) -> str | None:
        """Interpret the raw label for this feed without changing the observation."""
        if not swap or self.handedness is None:
            return self.handedness
        return "Right" if self.handedness == "Left" else "Left"


@dataclass(frozen=True, slots=True)
class TrackingFrame:
    # Hand order belongs to this result only.
    hands: tuple[TrackedHand, ...]
    captured_at: float
    timestamp_ms: int
    inference_seconds: float
    conversion_seconds: float | None = None


def normalized_to_pixel(x: float, y: float, width: int, height: int) -> Pixel:
    # Retain off-frame coordinates so the renderer can clip partially visible hands.
    return (
        width - 1 if x == 1.0 else floor(x * width),
        height - 1 if y == 1.0 else floor(y * height),
    )


def _points(landmarks: list) -> tuple[Point3, ...] | None:
    if len(landmarks) != LANDMARK_COUNT:
        return None
    try:
        points = tuple((point.x, point.y, point.z) for point in landmarks)
        if all(isfinite(value) for point in points for value in point):
            return points
    except (AttributeError, TypeError, ValueError, OverflowError):
        pass
    return None


def _handedness(categories: list) -> tuple[str | None, float | None]:
    label, best = None, None
    for category in categories:
        name = getattr(category, "category_name", None)
        score = getattr(category, "score", None)
        if name in ("Left", "Right") and isinstance(score, (int, float)) and 0 <= score <= 1:
            if best is None or score > best:
                label, best = name, float(score)
    return label, best


def _extract_hands(result: mp.tasks.vision.HandLandmarkerResult, width: int, height: int) -> tuple[TrackedHand, ...]:
    hands = []
    world_groups = result.hand_world_landmarks or ()
    labels = result.handedness or ()
    for index, landmarks in enumerate((result.hand_landmarks or ())[:config.MAX_HANDS]):
        points = _points(landmarks or [])
        if points is None:
            continue
        try:
            pixels = tuple(normalized_to_pixel(x, y, width, height) for x, y, _ in points)
        except (ValueError, OverflowError):
            continue
        if any(abs(axis) >= 2**30 for pixel in pixels for axis in pixel):
            continue
        world = _points(world_groups[index] or []) if index < len(world_groups) else None
        label, score = _handedness(labels[index] or []) if index < len(labels) else (None, None)
        hands.append(TrackedHand(points, pixels, world, label, score))
    return tuple(hands)


class HandTracker:
    def __init__(self, model_path: Path | None = None, *, clock: Callable[[], float] = perf_counter) -> None:
        self._model_path = config.MODEL_PATH if model_path is None else model_path
        self._clock = clock
        self._model: mp.tasks.vision.HandLandmarker | None = None
        self._rgb: ndarray | None = None
        self._last_timestamp_ms = -1

    def __enter__(self) -> "HandTracker":
        try:
            if not self._model_path.is_file():
                raise HandTrackingError(
                    f"Hand tracking model missing at {self._model_path}. Restore the local hand_landmarker.task model."
                )
            options = mp.tasks.vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(
                    model_asset_path=str(self._model_path), delegate=mp.tasks.BaseOptions.Delegate.CPU,
                ),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_hands=config.MAX_HANDS,
                min_hand_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
                min_hand_presence_confidence=config.MIN_PRESENCE_CONFIDENCE,
                min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
            )
            self._model = mp.tasks.vision.HandLandmarker.create_from_options(options)
        except (OSError, RuntimeError, ValueError) as error:
            if isinstance(error, HandTrackingError):
                raise
            raise HandTrackingError(
                f"Could not initialize hand tracking with {self._model_path}. Verify that the local model is valid."
            ) from error
        self._last_timestamp_ms = -1
        return self

    def track(
        self, frame: ndarray, *, captured_at: float, measure_conversion: bool = False,
    ) -> TrackingFrame:
        if self._model is None:
            raise HandTrackingError("Hand tracking is not initialized.")
        timestamp_ms = max(int(captured_at * 1000), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        conversion_started = self._clock() if measure_conversion else None
        try:
            self._rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB, dst=self._rgb)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=self._rgb)
            started_at = self._clock()
            result = self._model.detect_for_video(image, timestamp_ms)
            inference_seconds = self._clock() - started_at
        except (cv2.error, OSError, RuntimeError, ValueError) as error:
            raise HandTrackingError("MediaPipe could not process the webcam frame. Restart CADRE / 35.") from error
        height, width = frame.shape[:2]
        conversion = started_at - conversion_started if conversion_started is not None else None
        return TrackingFrame(
            _extract_hands(result, width, height), captured_at, timestamp_ms, inference_seconds, conversion,
        )

    def __exit__(self, *_exception: object) -> None:
        model, self._model = self._model, None
        self._rgb = None
        if model is not None:
            try:
                model.close()
            except (OSError, RuntimeError, ValueError):
                logging.exception("MediaPipe reported an error while closing the hand tracker.")
