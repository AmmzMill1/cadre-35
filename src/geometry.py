"""Virtual corners and axis-aligned rectangles in oriented frame pixels."""

from dataclasses import dataclass
from math import hypot, isfinite

import config

Point = tuple[float, float]


def classify_composition(ratio: float) -> str:
    if config.CAPTURE_SQUARE_RATIO_BAND[0] <= ratio <= config.CAPTURE_SQUARE_RATIO_BAND[1]:
        return "Square"
    if config.CAPTURE_PORTRAIT_RATIO_BAND[0] <= ratio <= config.CAPTURE_PORTRAIT_RATIO_BAND[1]:
        return "Portrait"
    return "Unsupported"


@dataclass(frozen=True, slots=True)
class VirtualCorner:
    point: Point
    used_fallback: bool


@dataclass(frozen=True, slots=True)
class Rectangle:
    left: float
    top: float
    right: float
    bottom: float

    @classmethod
    def between(cls, first: Point, second: Point) -> "Rectangle":
        left, right = sorted((first[0], second[0]))
        top, bottom = sorted((first[1], second[1]))
        return cls(left, top, right, bottom)

    @property
    def width(self) -> float:
        return self.right - self.left

    @property
    def height(self) -> float:
        return self.bottom - self.top

    @property
    def center(self) -> Point:
        return (self.left + self.width / 2, self.top + self.height / 2)

    @property
    def aspect_ratio(self) -> float:
        return self.width / self.height

    @property
    def corners(self) -> tuple[Point, Point, Point, Point]:
        return (
            (self.left, self.top), (self.right, self.top),
            (self.right, self.bottom), (self.left, self.bottom),
        )

    @property
    def composition(self) -> str:
        return classify_composition(self.aspect_ratio)

    def clipped_to(self, width: int, height: int) -> "Rectangle":
        return Rectangle(
            min(width - 1.0, max(0.0, self.left)), min(height - 1.0, max(0.0, self.top)),
            min(width - 1.0, max(0.0, self.right)), min(height - 1.0, max(0.0, self.bottom)),
        )


def estimate_virtual_corner(
    thumb_mcp: Point, index_mcp: Point, thumb_direction: Point, index_direction: Point, palm_scale: float,
) -> VirtualCorner | None:
    """Intersect projected MCP-to-tip axes, with a midpoint fallback for unstable lines."""
    tx, ty = thumb_direction
    ix, iy = index_direction
    if not all(map(isfinite, (*thumb_mcp, *index_mcp, tx, ty, ix, iy, palm_scale))):
        return None
    thumb_length = hypot(tx, ty)
    index_length = hypot(ix, iy)
    if min(thumb_length, index_length, palm_scale) <= 0:
        return None
    dx = index_mcp[0] - thumb_mcp[0]
    dy = index_mcp[1] - thumb_mcp[1]
    max_distance = palm_scale * config.MAX_CORNER_PALM_DISTANCE_RATIO
    if hypot(dx, dy) / 2 > max_distance:
        return None

    # Solve thumb_mcp + distance * thumb_direction on the index line.
    determinant = tx * iy - ty * ix
    if abs(determinant) >= config.MIN_CORNER_INTERSECTION_SINE * thumb_length * index_length:
        distance = (dx * iy - dy * ix) / determinant
        along_thumb = distance * tx, distance * ty
        x = thumb_mcp[0] + along_thumb[0]
        y = thumb_mcp[1] + along_thumb[1]
        if (isfinite(x) and isfinite(y) and hypot(*along_thumb) <= max_distance
                and hypot(x - index_mcp[0], y - index_mcp[1]) <= max_distance):
            return VirtualCorner((x, y), False)
    return VirtualCorner((thumb_mcp[0] + dx / 2, thumb_mcp[1] + dy / 2), True)
