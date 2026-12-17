"""Time-adjusted, velocity-adaptive filtering of two live frame corners."""

from dataclasses import dataclass
from math import expm1, hypot, isfinite, log1p

import config
from src.geometry import Point, Rectangle

CornerPair = tuple[Point, Point]
Roles = tuple[str, str]


@dataclass(frozen=True, slots=True)
class SmoothedFrame:
    roles: Roles
    corners: CornerPair
    rectangle: Rectangle
    display_bounds: Rectangle
    speeds: tuple[float, float]  # Frame diagonals per second.
    alphas: tuple[float, float]  # Effective weights after elapsed-time adjustment.


def _reference_alpha(speed: float) -> float:
    slow, medium, fast = config.SMOOTHING_SPEED_SLOW, config.SMOOTHING_SPEED_MEDIUM, config.SMOOTHING_SPEED_FAST
    low_alpha, mid_alpha, high_alpha = (
        config.SMOOTHING_ALPHA_SLOW, config.SMOOTHING_ALPHA_MEDIUM, config.SMOOTHING_ALPHA_FAST,
    )
    if speed <= slow:
        return low_alpha
    if speed < medium:
        return low_alpha + (mid_alpha - low_alpha) * (speed - slow) / (medium - slow)
    if speed < fast:
        return mid_alpha + (high_alpha - mid_alpha) * (speed - medium) / (fast - medium)
    return high_alpha


def _filter_corner(
    current: Point, previous_raw: Point, previous_filtered: Point, elapsed: float, frame_diagonal: float,
) -> tuple[Point, float, float]:
    speed = hypot(current[0] - previous_raw[0], current[1] - previous_raw[1]) / elapsed / frame_diagonal
    # A large remaining gap keeps the filter responsive as a fast movement stops.
    # The gap is measured over one reference frame and does not predict future positions.
    gap_speed = hypot(current[0] - previous_filtered[0], current[1] - previous_filtered[1])
    gap_speed *= config.SMOOTHING_REFERENCE_FPS / frame_diagonal
    reference = _reference_alpha(max(speed, gap_speed))
    # Equivalent to 1 - (1 - reference) ** elapsed_reference_frames, without cancellation near zero.
    alpha = 1.0 if reference == 1 else -expm1(log1p(-reference) * elapsed * config.SMOOTHING_REFERENCE_FPS)
    x, y = previous_filtered
    return (x + alpha * (current[0] - x), y + alpha * (current[1] - y)), speed, alpha


def _bounds(corners: CornerPair, roles: Roles, size: tuple[int, int]) -> tuple[Rectangle, Rectangle] | None:
    top, bottom = corners
    width, height = size
    if top[1] >= bottom[1] or (top[0] >= bottom[0] if roles[0] == "TL" else top[0] <= bottom[0]):
        return None
    rectangle = Rectangle.between(top, bottom)
    display = rectangle.clipped_to(width, height)
    if (display.width <= 0 or display.height <= 0
            or display.width + 1e-9 < width * config.MIN_FRAME_WIDTH_RATIO
            or display.height + 1e-9 < height * config.MIN_FRAME_HEIGHT_RATIO):
        return None
    return rectangle, display


class RectangleSmoother:
    """Store only the previous observation and output in top/bottom role order."""

    def __init__(self, *, enabled: bool = True) -> None:
        if enabled and not (
            0 < config.SMOOTHING_ALPHA_SLOW <= config.SMOOTHING_ALPHA_MEDIUM <= config.SMOOTHING_ALPHA_FAST <= 1
            and 0 <= config.SMOOTHING_SPEED_SLOW < config.SMOOTHING_SPEED_MEDIUM < config.SMOOTHING_SPEED_FAST
            and all(isfinite(value) and value > 0 for value in (
                config.SMOOTHING_SPEED_FAST, config.SMOOTHING_REFERENCE_FPS, config.SMOOTHING_MAX_GAP_SECONDS,
            ))
        ):
            raise ValueError("Check smoothing settings: ordered alpha and speed thresholds, positive finite FPS and gap.")
        self.enabled = enabled
        self.reset()

    def reset(self) -> None:
        self._timestamp: float | None = None
        self._raw: CornerPair | None = None
        self._output: SmoothedFrame | None = None
        self._size: tuple[int, int] | None = None

    def update(
        self, corners: CornerPair, roles: Roles, *, frame_size: tuple[int, int], timestamp: float,
    ) -> SmoothedFrame | None:
        if roles in (("BR", "TL"), ("BL", "TR")):
            corners = corners[1], corners[0]
            roles = roles[1], roles[0]
        width, height = frame_size
        if (roles not in (("TL", "BR"), ("TR", "BL")) or min(width, height) < 2
                or not isfinite(timestamp) or not all(isfinite(v) for point in corners for v in point)):
            self.reset()
            return None
        if self._timestamp is not None and timestamp <= self._timestamp:
            self.reset()
            return None
        margin = config.MAX_FRAME_CORNER_OVERSHOOT_RATIO
        if any(not (-width * margin <= x <= width - 1 + width * margin
                    and -height * margin <= y <= height - 1 + height * margin) for x, y in corners):
            self.reset()
            return None
        raw_bounds = _bounds(corners, roles, frame_size)
        if raw_bounds is None:
            self.reset()
            return None

        previous, previous_raw, previous_time = self._output, self._raw, self._timestamp
        output = SmoothedFrame(roles, corners, *raw_bounds, (0.0, 0.0), (1.0, 1.0))
        if (self.enabled and previous is not None and previous_raw is not None and previous_time is not None
                and previous.roles == roles and self._size == frame_size):
            elapsed = timestamp - previous_time
            if elapsed <= config.SMOOTHING_MAX_GAP_SECONDS:
                diagonal = hypot(width, height)
                first, speed1, alpha1 = _filter_corner(corners[0], previous_raw[0], previous.corners[0], elapsed, diagonal)
                second, speed2, alpha2 = _filter_corner(corners[1], previous_raw[1], previous.corners[1], elapsed, diagonal)
                filtered_bounds = _bounds((first, second), roles, frame_size)
                # Differing per-corner weights can cross or squeeze the display bounds on a fast move.
                if filtered_bounds is None:
                    output = SmoothedFrame(roles, corners, *raw_bounds, (speed1, speed2), (1.0, 1.0))
                else:
                    output = SmoothedFrame(
                        roles, (first, second), *filtered_bounds, (speed1, speed2), (alpha1, alpha2),
                    )

        self._timestamp, self._raw, self._output, self._size = timestamp, corners, output, frame_size
        return output
