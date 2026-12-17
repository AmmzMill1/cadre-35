"""Fixed-reference comparison of raw and smoothed framing geometry."""

from dataclasses import dataclass
from math import hypot, isfinite

import config
from src.geometry import Rectangle


@dataclass(frozen=True, slots=True)
class Composition:
    raw: Rectangle
    smoothed: Rectangle
    bounds: Rectangle
    frame_size: tuple[int, int]
    roles: tuple[str, str]

    @property
    def valid(self) -> bool:
        width, height = self.frame_size
        return (
            width > 1 and height > 1 and self.roles in (("TL", "BR"), ("TR", "BL"))
            and all(_valid_rectangle(rect) for rect in (self.raw, self.smoothed, self.bounds))
            and 0 <= self.bounds.left < self.bounds.right <= width - 1
            and 0 <= self.bounds.top < self.bounds.bottom <= height - 1
        )


def _valid_rectangle(rect: Rectangle) -> bool:
    return (rect.width > 0 and rect.height > 0 and isfinite(rect.width) and isfinite(rect.height)
            and all(map(isfinite, (rect.left, rect.top, rect.right, rect.bottom))))


@dataclass(frozen=True, slots=True)
class Displacement:
    center_x: float
    center_y: float
    width_fraction: float
    height_fraction: float
    corner_pixels: float  # Euclidean distance in reference-resolution pixels.


@dataclass(frozen=True, slots=True)
class StabilityAssessment:
    raw: Displacement | None
    smoothed: Displacement | None
    reason: str | None

    @property
    def stable(self) -> bool:
        return self.reason is None


def _measure(reference: Rectangle, current: Rectangle, scale_x: float, scale_y: float) -> Displacement:
    left, right = current.left - reference.left, current.right - reference.right
    top, bottom = current.top - reference.top, current.bottom - reference.bottom
    return Displacement(
        abs(left + right) / 2, abs(top + bottom) / 2,
        abs(right - left) / reference.width, abs(bottom - top) / reference.height,
        hypot(max(abs(left), abs(right)) / scale_x, max(abs(top), abs(bottom)) / scale_y),
    )


def _rejection(value: Displacement, scale_x: float, scale_y: float) -> str | None:
    epsilon = 1e-9  # The threshold is inclusive despite floating-point roundoff.
    if value.center_x > config.STABILITY_CENTER_X_TOLERANCE * scale_x + epsilon:
        return "horizontal centre moved"
    if value.center_y > config.STABILITY_CENTER_Y_TOLERANCE * scale_y + epsilon:
        return "vertical centre moved"
    if value.width_fraction > config.STABILITY_WIDTH_TOLERANCE + epsilon:
        return "width changed"
    if value.height_fraction > config.STABILITY_HEIGHT_TOLERANCE + epsilon:
        return "height changed"
    if value.corner_pixels > config.STABILITY_CORNER_TOLERANCE + epsilon:
        return "corner moved"
    return None


def compare_stability(reference: Composition, current: Composition) -> StabilityAssessment:
    """Compare two validated compositions against the fixed attempt anchor."""
    if (reference.roles != current.roles or reference.frame_size != current.frame_size):
        return StabilityAssessment(None, None, "Composition orientation or resolution changed")
    width, height = current.frame_size
    scale_x = width / config.STABILITY_REFERENCE_WIDTH
    scale_y = height / config.STABILITY_REFERENCE_HEIGHT
    raw = _measure(reference.raw, current.raw, scale_x, scale_y)
    smoothed = _measure(reference.smoothed, current.smoothed, scale_x, scale_y)
    raw_reason = _rejection(raw, scale_x, scale_y)
    smooth_reason = _rejection(smoothed, scale_x, scale_y)
    reason = f"Raw {raw_reason}" if raw_reason else f"Smoothed {smooth_reason}" if smooth_reason else None
    return StabilityAssessment(raw, smoothed, reason)
