"""Own one immutable artwork snapshot and composite it into the current preview."""

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

import config
from src.artwork_manager import ArtworkManager, ArtworkTarget, PreparedArtwork
from src.geometry import Rectangle
from src.personal_library import PERSONAL_SOURCE
from src.state_machine import CaptureEvent
from src.visual_style import REVEAL_SECONDS
from tools.asset_catalog import AssetError


@dataclass(frozen=True, slots=True, eq=False)
class LockedArtwork:
    capture_id: int
    capture_timestamp: float
    source_frame_size: tuple[int, int]
    bounds: Rectangle
    origin: tuple[int, int]
    prepared: PreparedArtwork

    @classmethod
    def from_capture(cls, event: CaptureEvent, prepared: PreparedArtwork) -> "LockedArtwork":
        if not event.geometry.valid or prepared.target != ArtworkTarget.from_capture(event):
            raise AssetError("Prepared artwork does not match the captured geometry.")
        expected = (prepared.target.height, prepared.target.width, 3)
        if prepared.pixels.shape != expected or prepared.pixels.dtype != np.uint8:
            raise AssetError("Prepared artwork does not match the captured BGR pixel dimensions.")
        pixels = prepared.pixels
        if pixels.flags.writeable:
            pixels.setflags(write=False)
        return cls(
            event.capture_id, event.timestamp, event.geometry.frame_size, event.bounds,
            (round(event.bounds.left), round(event.bounds.top)), prepared,
        )


def _preview_views(
    frame: np.ndarray, artwork: LockedArtwork, clip: Rectangle | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8 or not frame.flags.writeable:
        raise AssetError("The preview must be a writable 8-bit BGR frame.")
    x, y = artwork.origin
    pixels = artwork.prepared.pixels
    image_height, image_width = pixels.shape[:2]
    height, width = frame.shape[:2]
    left, top = max(0, x), max(0, y)
    right, bottom = min(width, x + image_width), min(height, y + image_height)
    if clip is not None:
        left, top = max(left, round(clip.left)), max(top, round(clip.top))
        right, bottom = min(right, round(clip.right)), min(bottom, round(clip.bottom))
    if right <= left or bottom <= top:
        return None
    return frame[top:bottom, left:right], pixels[top - y:bottom - y, left - x:right - x]


def composite_artwork(frame: np.ndarray, artwork: LockedArtwork) -> bool:
    """Copy only the visible intersection at its original pixel scale."""
    views = _preview_views(frame, artwork)
    if views is None:
        return False
    destination, pixels = views
    destination[:] = pixels
    return True


def _blend(views: tuple[np.ndarray, np.ndarray] | None, opacity: float) -> None:
    if views is not None and opacity > 0:
        destination, pixels = views
        cv2.addWeighted(destination, 1.0 - opacity, pixels, opacity, 0, dst=destination)


@dataclass(frozen=True, slots=True)
class _Transition:
    started_at: float
    previous: LockedArtwork | None


class ArtworkReveal:
    """Prepare and draw a candidate, then commit it only after preview submission."""

    def __init__(
        self, manager: ArtworkManager, *, clock: Callable[[], float] = perf_counter,
        record: Callable[[str, float], None] | None = None,
    ) -> None:
        self.manager = manager
        self._clock = clock
        self._record = record
        self._transition: _Transition | None = None
        self.locked: LockedArtwork | None = None
        self.presented = self.failed = 0
        self.last_failure: str | None = None
        self.preparation_seconds = self.composite_seconds = 0.0
        self._feedback: tuple[str, float] | None = None

    @property
    def transition_bytes(self) -> int:
        previous = self._transition.previous if self._transition is not None else None
        return previous.prepared.pixels.nbytes if previous is not None else 0

    def _draw_locked(self, frame: np.ndarray) -> None:
        artwork, transition = self.locked, self._transition
        if artwork is None:
            return
        if transition is not None:
            now = self._clock()
            if now < transition.started_at + REVEAL_SECONDS:
                alpha = max(0.0, (now - transition.started_at) / REVEAL_SECONDS)
                if transition.previous is not None:
                    _blend(_preview_views(frame, transition.previous), 1.0 - alpha)
                    # Preserve the outgoing pixels at full strength inside the incoming ROI
                    # so the overlapping area dissolves directly from one image to the other.
                    x, y = artwork.origin
                    height, width = artwork.prepared.pixels.shape[:2]
                    overlap = _preview_views(frame, transition.previous, Rectangle(x, y, x + width, y + height))
                    if overlap is not None:
                        destination, pixels = overlap
                        destination[:] = pixels
                _blend(_preview_views(frame, artwork), alpha)
                return
            self._transition = None
        composite_artwork(frame, artwork)

    def _fail(self, error: AssetError) -> None:
        self.failed += 1
        self.last_failure = str(error)
        self._feedback = ("Artwork unavailable", self._clock() + config.CAPTURE_CONFIRM_SECONDS)

    def prepare(self, event: CaptureEvent, frame_size: tuple[int, int]) -> LockedArtwork | None:
        started = self._clock()
        try:
            if event.geometry.frame_size != frame_size or not event.geometry.valid:
                raise AssetError("Capture bounds do not match the current preview.")
            return LockedArtwork.from_capture(event, self.manager.prepare_capture(event))
        except AssetError as error:
            self._fail(error)
            return None
        finally:
            self.preparation_seconds = self._clock() - started
            if self._record is not None:
                self._record("Artwork preparation total", self.preparation_seconds)

    def draw(
        self, frame: np.ndarray, candidate: LockedArtwork | None, *, measure: bool = False,
    ) -> LockedArtwork | None:
        if candidate is None and self.locked is None:
            return None
        started = self._clock() if measure or self._record is not None else None
        try:
            if candidate is not None:
                try:
                    if _preview_views(frame, candidate) is None:
                        raise AssetError("The candidate falls outside the preview.")
                except AssetError as error:
                    self._fail(error)
                else:
                    self._draw_locked(frame)
                    return candidate
            self._draw_locked(frame)
            return None
        finally:
            if started is not None:
                self.composite_seconds = self._clock() - started
                if self._record is not None:
                    self._record("Artwork compositing", self.composite_seconds)

    def submitted(self, candidate: LockedArtwork, timestamp: float) -> None:
        self.manager.commit_presented(candidate.prepared)
        self._transition = _Transition(timestamp, self.locked)
        self.locked = candidate
        self.presented += 1
        self._feedback = ("Revealed", timestamp + config.CAPTURE_CONFIRM_SECONDS)

    def feedback(self) -> str | None:
        if self._feedback is not None:
            message, deadline = self._feedback
            if self._clock() < deadline:
                return message
            self._feedback = None
        return None

    def reset(self) -> None:
        self.locked = None
        self._transition = None
        self._feedback = None
        self.composite_seconds = 0.0

    def diagnostics(self) -> tuple[str, ...]:
        cache = self.manager.cache.stats
        lines = []
        if self.locked is None:
            lines.append("Artwork: unlocked")
        else:
            prepared = self.locked.prepared
            asset, target = prepared.artwork, prepared.target
            category = f"{asset.category}/{asset.orientation}"
            if asset.source == PERSONAL_SOURCE:
                category += " | Personal Library"
            lines.extend((
                f"Artwork: {asset.title[:64]} | {asset.identifier[:65]}",
                f"{category} | xy {self.locked.origin[0]},{self.locked.origin[1]}"
                f" | {target.width}x{target.height} {target.orientation}"
                f" | {prepared.method} {prepared.retained_fraction:.0%}",
            ))
        lines.extend((
            f"Artwork prep {self.preparation_seconds * 1000:.2f} ms | Copy {self.composite_seconds * 1000:.3f} ms"
            f" | Reveals {self.presented} | Failures {self.failed}",
            f"Cache {cache.entries} images / {cache.bytes / 2**20:.1f} MiB | Hits {cache.hits} | Misses {cache.misses}",
        ))
        if self.last_failure:
            lines.append(f"Last artwork failure: {self.last_failure[:120]}")
        return tuple(lines)
