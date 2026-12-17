"""Evaluate opposing L shapes and keep bounded, session-local continuity."""

from dataclasses import dataclass, replace
from math import cos, hypot, radians

import config
from src.geometry import Point, Rectangle, VirtualCorner, estimate_virtual_corner
from src.gesture_detector import GestureEvaluation


@dataclass(frozen=True, slots=True)
class FrameCorner:
    role: str
    anchor: VirtualCorner


@dataclass(frozen=True, slots=True)
class FramingEvaluation:
    timestamp_ms: int
    valid_hand_count: int
    reason: str | None
    corners: tuple[FrameCorner, ...] = ()
    raw_rectangle: Rectangle | None = None
    rectangle: Rectangle | None = None
    maintained: bool = False
    fresh: bool = True

    @property
    def valid(self) -> bool:
        return self.rectangle is not None


def _corner(gesture: GestureEvaluation) -> VirtualCorner | None:
    if (gesture.thumb_mcp is None or gesture.index_mcp is None or gesture.thumb_direction is None
            or gesture.index_direction is None or gesture.palm_scale is None):
        return None
    return estimate_virtual_corner(
        gesture.thumb_mcp, gesture.index_mcp, gesture.thumb_direction, gesture.index_direction, gesture.palm_scale,
    )


def _digit_alignment(gesture: GestureEvaluation, interior: Point, limit: float) -> str | None:
    thumb, index = gesture.thumb_direction, gesture.index_direction
    assert thumb is not None and index is not None  # Required by corner estimation.
    horizontal, vertical = (thumb, index) if abs(thumb[0]) >= abs(index[0]) else (index, thumb)
    if min(abs(horizontal[0]), abs(vertical[1])) < limit:
        return "Align one digit horizontally and one vertically"
    if horizontal[0] * interior[0] < limit or vertical[1] * interior[1] < limit:
        return "Point both Ls toward the rectangle interior"
    return None


def evaluate_framing(
    gestures: tuple[GestureEvaluation, ...], *, frame_size: tuple[int, int], timestamp_ms: int,
    allow_maintenance: bool = False,
) -> FramingEvaluation:
    valid_count = sum(gesture.valid or (allow_maintenance and gesture.maintainable) for gesture in gestures)
    if len(gestures) != 2 or valid_count != 2:
        return FramingEvaluation(timestamp_ms, valid_count, "Form two valid L shapes")
    if any(gesture.timestamp_ms != timestamp_ms for gesture in gestures):
        return FramingEvaluation(timestamp_ms, valid_count, "Hand results are from different frames")

    width, height = frame_size
    if min(width, height) <= 1:
        return FramingEvaluation(timestamp_ms, valid_count, "Invalid frame dimensions")
    first, second = gestures
    first_corner, second_corner = _corner(first), _corner(second)
    if first_corner is None or second_corner is None:
        return FramingEvaluation(timestamp_ms, valid_count, "Unreliable virtual corner")
    if first_corner.point[1] > second_corner.point[1]:
        first, second = second, first
        first_corner, second_corner = second_corner, first_corner

    raw = Rectangle.between(first_corner.point, second_corner.point)
    margin = config.MAX_FRAME_CORNER_OVERSHOOT_RATIO
    if (raw.left < -width * margin or raw.right > width - 1 + width * margin
            or raw.top < -height * margin or raw.bottom > height - 1 + height * margin):
        return FramingEvaluation(timestamp_ms, valid_count, "Virtual corner too far outside preview", raw_rectangle=raw)
    clipped = raw.clipped_to(width, height)
    size_reason = None
    if clipped.width <= 0 or clipped.width + 1e-9 < width * config.MIN_FRAME_WIDTH_RATIO:
        size_reason = "Move corners farther apart horizontally"
    elif clipped.height <= 0 or clipped.height + 1e-9 < height * config.MIN_FRAME_HEIGHT_RATIO:
        size_reason = "Move corners farther apart vertically"
    if size_reason:
        return FramingEvaluation(timestamp_ms, valid_count, size_reason, raw_rectangle=raw)

    top_left = first_corner.point[0] < second_corner.point[0]
    roles = ("TL", "BR") if top_left else ("TR", "BL")
    corners = (FrameCorner(roles[0], first_corner), FrameCorner(roles[1], second_corner))
    inward_x = 1 if top_left else -1
    limit = cos(radians(config.AXIS_ALIGNMENT_TOLERANCE)) - 1e-9
    reason = _digit_alignment(first, (inward_x, 1), limit) or _digit_alignment(second, (-inward_x, -1), limit)
    return FramingEvaluation(timestamp_ms, valid_count, reason, corners, raw, None if reason else clipped)


class FramingContinuity:
    """Briefly maintain an established pair using only current hand geometry."""

    def __init__(self) -> None:
        self._last_stamp: int | None = None
        self.reset()

    def reset(self) -> None:
        self._strict_since: float | None = None
        self._last_strict: tuple[float, tuple[int, int], FramingEvaluation] | None = None

    def evaluate(
        self, gestures: tuple[GestureEvaluation, ...], *, frame_size: tuple[int, int],
        timestamp_ms: int, observed_at: float, fresh: bool,
    ) -> FramingEvaluation:
        if not fresh or (self._last_stamp is not None and timestamp_ms <= self._last_stamp):
            self.reset()
            return FramingEvaluation(
                timestamp_ms, sum(gesture.valid for gesture in gestures), "Tracking result too old", fresh=False,
            )
        self._last_stamp = timestamp_ms
        strict = evaluate_framing(gestures, frame_size=frame_size, timestamp_ms=timestamp_ms)
        previous = self._last_strict
        if previous is not None and (
            frame_size != previous[1] or not 0 < observed_at - previous[0] <= config.TRACKING_STALE_TIMEOUT
        ):
            self.reset()
            previous = None
        if strict.valid:
            if self._strict_since is None or previous is None or any(
                old.role != new.role for old, new in zip(previous[2].corners, strict.corners)
            ):
                self._strict_since = observed_at
            self._last_strict = observed_at, frame_size, strict
            return strict
        if (previous is not None and self._strict_since is not None
                and previous[0] - self._strict_since >= config.GESTURE_ACTIVATION_SECONDS
                and observed_at - previous[0] <= config.GESTURE_MAINTENANCE_SECONDS
                and any(gesture.maintainable for gesture in gestures)):
            relaxed = evaluate_framing(
                gestures, frame_size=frame_size, timestamp_ms=timestamp_ms, allow_maintenance=True,
            )
            if relaxed.valid and all(
                old.role == new.role and hypot(
                    (old.anchor.point[0] - new.anchor.point[0]) * config.STABILITY_REFERENCE_WIDTH / frame_size[0],
                    (old.anchor.point[1] - new.anchor.point[1]) * config.STABILITY_REFERENCE_HEIGHT / frame_size[1],
                ) <= config.GESTURE_MAINTENANCE_CORNER_PX
                for old, new in zip(previous[2].corners, relaxed.corners)
            ):
                return replace(relaxed, maintained=True)
        self.reset()
        return strict
