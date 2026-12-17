"""Independent geometric evaluation of an individual framing hand."""

from dataclasses import dataclass
from math import acos, degrees, hypot, isfinite
from typing import TYPE_CHECKING

import config

if TYPE_CHECKING:
    from src.hand_tracker import TrackedHand

Point = tuple[float, float]
_ANGLE_EPSILON = 1e-9


@dataclass(frozen=True, slots=True)
class DigitEvaluation:
    extended: bool
    joint_angles: tuple[float, ...]
    reach_ratio: float


@dataclass(frozen=True, slots=True)
class GestureEvaluation:
    timestamp_ms: int
    handedness: str | None
    reasons: tuple[str, ...]
    index: DigitEvaluation | None = None
    thumb: DigitEvaluation | None = None
    remaining_fingers: tuple[DigitEvaluation, ...] = ()
    remaining_ok: bool | None = None
    thumb_index_angle: float | None = None
    thumb_direction: Point | None = None
    index_direction: Point | None = None
    palm_scale: float | None = None
    thumb_to_index_mcp_ratio: float | None = None
    tip_separation_ratio: float | None = None
    thumb_mcp: Point | None = None
    index_mcp: Point | None = None
    maintainable: bool = False

    @property
    def valid(self) -> bool:
        return not self.reasons


def _vector(start: Point, end: Point) -> Point:
    return end[0] - start[0], end[1] - start[1]


def _direction(vector: Point, minimum: float) -> Point:
    length = hypot(*vector)
    if not isfinite(length) or length <= 0 or length < minimum:
        raise ValueError("Near-zero projected segment")
    return vector[0] / length, vector[1] / length


def _angle(a: Point, b: Point) -> float:
    dot = a[0] * b[0] + a[1] * b[1]
    return degrees(acos(max(-1.0, min(1.0, dot))))


def _joint(points: tuple[Point, ...], previous: int, joint: int, following: int, minimum: float) -> float:
    return _angle(
        _direction(_vector(points[joint], points[previous]), minimum),
        _direction(_vector(points[joint], points[following]), minimum),
    )


def evaluate_hand(hand: "TrackedHand", *, frame_size: tuple[int, int], timestamp_ms: int) -> GestureEvaluation:
    """Evaluate geometry in continuous frame pixels, independently of handedness."""
    handedness = hand.anatomical_handedness(swap=config.SWAP_HANDEDNESS)
    width, height = frame_size
    try:
        if width <= 0 or height <= 0 or len(hand.normalized) != 21:
            raise ValueError
        points = tuple((x * width, y * height) for x, y, _ in hand.normalized)
        if not all(isfinite(v) for point in hand.normalized for v in point) or not all(
            isfinite(v) for point in points for v in point
        ):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        return GestureEvaluation(timestamp_ms, handedness, ("Invalid landmarks",))

    palm = hypot(*_vector(points[0], points[9]))
    if not isfinite(palm) or palm <= 0 or palm < min(width, height) * config.MIN_PALM_FRAME_RATIO:
        return GestureEvaluation(timestamp_ms, handedness, ("Palm projection too small",))
    minimum = palm * config.MIN_JOINT_SEGMENT_RATIO
    try:
        pip = _joint(points, 5, 6, 7, minimum)
        dip = _joint(points, 6, 7, 8, minimum)
        thumb_mcp = _joint(points, 1, 2, 3, minimum)
        thumb_ip = _joint(points, 2, 3, 4, minimum)
        index_vector = _vector(points[5], points[8])
        thumb_vector = _vector(points[2], points[4])
        # A folded finger can fold directly back onto its knuckle. Its reach
        # fails as expected, while its projection cannot define an L angle.
        index_reach = hypot(*index_vector) / palm
        thumb_reach = hypot(*thumb_vector) / palm
        index_direction = _direction(index_vector, minimum) if index_reach >= config.MIN_JOINT_SEGMENT_RATIO else None
        thumb_direction = _direction(thumb_vector, minimum) if thumb_reach >= config.MIN_JOINT_SEGMENT_RATIO else None
        remaining = []
        for mcp in (9, 13, 17):
            angle = _joint(points, mcp, mcp + 1, mcp + 2, minimum)
            reach = hypot(*_vector(points[mcp], points[mcp + 3])) / palm
            extended = (
                angle + _ANGLE_EPSILON >= config.OTHER_PIP_EXTENDED_ANGLE
                and reach >= config.OTHER_FINGER_EXTENDED_REACH_RATIO
            )
            remaining.append(DigitEvaluation(extended, (angle,), reach))
    except ValueError:
        return GestureEvaluation(timestamp_ms, handedness, ("Unreliable joint geometry",), palm_scale=palm)

    thumb_separation = hypot(*_vector(points[4], points[5])) / palm
    tip_separation = hypot(*_vector(points[4], points[8])) / palm
    index_ok = (
        pip + _ANGLE_EPSILON >= config.INDEX_PIP_MIN_ANGLE
        and dip + _ANGLE_EPSILON >= config.INDEX_DIP_MIN_ANGLE
        and index_reach >= config.INDEX_MIN_REACH_RATIO
    )
    thumb_ok = (
        thumb_ip + _ANGLE_EPSILON >= config.THUMB_IP_MIN_ANGLE
        and thumb_reach >= config.THUMB_MIN_REACH_RATIO
        and thumb_separation >= config.THUMB_INDEX_MCP_MIN_RATIO
    )
    remaining_ok = sum(finger.extended for finger in remaining) <= config.MAX_EXTENDED_OTHER_FINGERS
    angle = _angle(thumb_direction, index_direction) if thumb_direction and index_direction else None
    reasons = []
    if not index_ok:
        reasons.append("Index bent" if (
            pip + _ANGLE_EPSILON < config.INDEX_PIP_MIN_ANGLE or dip + _ANGLE_EPSILON < config.INDEX_DIP_MIN_ANGLE
        ) else "Index reach short")
    if not thumb_ok:
        if thumb_ip + _ANGLE_EPSILON < config.THUMB_IP_MIN_ANGLE:
            reasons.append("Thumb bent")
        elif thumb_reach < config.THUMB_MIN_REACH_RATIO:
            reasons.append("Thumb reach short")
        else:
            reasons.append("Thumb close to palm")
    if tip_separation < config.L_MIN_TIP_SEPARATION_RATIO:
        reasons.append("Tips too close")
    if angle is None:
        reasons.append("Missing digit direction")
    elif angle + _ANGLE_EPSILON < config.L_ANGLE_MIN:
        reasons.append("L angle too narrow")
    elif angle - _ANGLE_EPSILON > config.L_ANGLE_MAX:
        reasons.append("L angle too wide")
    if not remaining_ok:
        reasons.append("Other fingers extended")
    # Only modest joint bends may be relaxed. Direction, projected reach and all
    # remaining-finger checks still have to pass the initial thresholds.
    maintainable = (
        bool(reasons) and all(reason in ("Index bent", "Thumb bent") for reason in reasons)
        and pip + _ANGLE_EPSILON >= config.MAINTAIN_INDEX_PIP_MIN_ANGLE
        and dip + _ANGLE_EPSILON >= config.MAINTAIN_INDEX_DIP_MIN_ANGLE
        and thumb_ip + _ANGLE_EPSILON >= config.MAINTAIN_THUMB_IP_MIN_ANGLE
        and index_reach >= config.INDEX_MIN_REACH_RATIO
        and thumb_reach >= config.THUMB_MIN_REACH_RATIO
        and thumb_separation >= config.THUMB_INDEX_MCP_MIN_RATIO
    )
    return GestureEvaluation(
        timestamp_ms, handedness, tuple(reasons),
        index=DigitEvaluation(index_ok, (pip, dip), index_reach),
        thumb=DigitEvaluation(thumb_ok, (thumb_mcp, thumb_ip), thumb_reach),
        remaining_fingers=tuple(remaining), remaining_ok=remaining_ok,
        thumb_index_angle=angle, thumb_direction=thumb_direction, index_direction=index_direction,
        palm_scale=palm, thumb_to_index_mcp_ratio=thumb_separation, tip_separation_ratio=tip_separation,
        thumb_mcp=points[2], index_mcp=points[5],
        maintainable=maintainable,
    )
