"""Session-local capture intention state. No images or capture history."""

from dataclasses import dataclass
from enum import Enum
from math import isfinite

import config
from src.geometry import Rectangle
from src.stability import Composition, StabilityAssessment, compare_stability


class CaptureState(Enum):
    IDLE = "IDLE"
    FRAMING = "FRAMING"
    HOLDING = "HOLDING"
    CAPTURED = "CAPTURED"
    WAIT_FOR_RELEASE = "WAIT_FOR_RELEASE"


@dataclass(frozen=True, slots=True)
class CaptureEvent:
    capture_id: int
    timestamp: float
    geometry: Composition
    hold_seconds: float
    classification: str

    @property
    def bounds(self) -> Rectangle:
        return self.geometry.bounds

    @property
    def width(self) -> float:
        return self.bounds.width

    @property
    def height(self) -> float:
        return self.bounds.height

    @property
    def center(self) -> tuple[float, float]:
        return self.bounds.center

    @property
    def aspect_ratio(self) -> float:
        return self.bounds.aspect_ratio


@dataclass(frozen=True, slots=True)
class CaptureUpdate:
    state: CaptureState
    activated: bool
    fresh: bool
    hold_seconds: float
    progress: float
    release_seconds: float
    capture_count: int
    reason: str | None
    reference: Composition | None
    assessment: StabilityAssessment | None
    retained: Rectangle | None
    confirming: bool
    event: CaptureEvent | None = None
    classification: str = "Unsupported"
    eligible: bool = False


class CaptureMachine:
    """Accept one observation per preview frame and emit a capture on its transition only."""

    def __init__(self) -> None:
        self.state = CaptureState.IDLE
        self.capture_count = 0
        self._last_sample: float | None = None
        self._last_update: float | None = None
        self._armed_since: float | None = None
        self._released_since: float | None = None
        self._reference: Composition | None = None
        self._hold_since: float | None = None
        self._recent_outline: tuple[float, Rectangle] | None = None
        self._confirm_until: float | None = None

    @property
    def _waiting(self) -> bool:
        return self.state in (CaptureState.CAPTURED, CaptureState.WAIT_FOR_RELEASE)

    def _clear_attempt(self) -> None:
        self._armed_since = self._hold_since = None
        self._reference = None

    def reset(self, *, gesture_present: bool) -> None:
        self.state = CaptureState.WAIT_FOR_RELEASE if gesture_present or self._waiting else CaptureState.IDLE
        self._clear_attempt()
        self._released_since = self._confirm_until = None
        self._recent_outline = None

    def update(
        self, composition: Composition | None, *, observed_at: float, now: float,
        allow_visual_grace: bool = False, release_observed: bool = True,
        available_families: frozenset[str] = frozenset({"Square", "Portrait"}),
        strict_gesture: bool = True,
    ) -> CaptureUpdate:
        if self.state is CaptureState.CAPTURED:
            self.state = CaptureState.WAIT_FOR_RELEASE

        ordered = (
            isfinite(observed_at) and isfinite(now) and observed_at <= now
            and (self._last_sample is None or observed_at > self._last_sample)
            and (self._last_update is None or now >= self._last_update)
        )
        gap = self._last_sample is not None and observed_at - self._last_sample > config.TRACKING_STALE_TIMEOUT
        if ordered:
            self._last_sample = observed_at
            self._last_update = now
        fresh = ordered and now - observed_at <= config.TRACKING_STALE_TIMEOUT
        if gap or not fresh:
            self._clear_attempt()
            self._released_since = None
            self._recent_outline = None
            if not self._waiting:
                self.state = CaptureState.IDLE

        valid = fresh and composition is not None and composition.valid
        classification = composition.bounds.composition if valid else "Unsupported"
        raw = composition.raw.clipped_to(*composition.frame_size) if valid else None
        same_family = raw is not None and raw.height > 0 and raw.composition == classification
        eligible = valid and classification != "Unsupported" and same_family and classification in available_families
        held = released = 0.0
        reason = None
        assessment = None
        event = None
        retained = None
        if valid:
            self._recent_outline = (observed_at, composition.bounds)
        elif fresh and allow_visual_grace and self._recent_outline is not None:
            prior_time, prior_bounds = self._recent_outline
            if now - prior_time <= config.TRACKING_GRACE_SECONDS:
                retained = prior_bounds
            else:
                self._recent_outline = None
        else:
            self._recent_outline = None

        if self._waiting:
            if valid or not fresh or not release_observed:
                self._released_since = None
            else:
                if self._released_since is None:
                    self._released_since = observed_at
                released = observed_at - self._released_since
                if released >= config.GESTURE_RELEASE_SECONDS:
                    self.state = CaptureState.IDLE
                    self._released_since = None
            if not fresh:
                reason = "Tracking is not fresh"
            elif self.state is CaptureState.WAIT_FOR_RELEASE:
                reason = "Confirming release" if self._released_since is not None else "Release to rearm"
        elif not eligible or (not strict_gesture and (
            self._reference is None or self._reference.bounds.composition != classification
        )):
            self.state = CaptureState.IDLE
            self._clear_attempt()
            if not valid:
                reason = "Tracking is not fresh" if not fresh else "Invalid framing"
            elif classification == "Unsupported":
                reason = "Unsupported composition"
            elif not same_family:
                reason = "Composition is settling"
            elif classification not in available_families:
                reason = f"No personal {classification.lower()} artwork"
            else:
                reason = "Confirm gesture before holding"
        else:
            if self._armed_since is None:
                self._armed_since = observed_at
            if observed_at - self._armed_since < config.GESTURE_ACTIVATION_SECONDS:
                reason = "Confirming gesture"
            elif self._reference is None or self._reference.bounds.composition != classification:
                self.state = CaptureState.FRAMING
                self._reference, self._hold_since = composition, observed_at
                reason = "Stability reference set"
            else:
                assessment = compare_stability(self._reference, composition)
                if not assessment.stable:
                    self.state = CaptureState.FRAMING
                    if strict_gesture:
                        self._reference, self._hold_since = composition, observed_at
                    else:
                        self._clear_attempt()
                    reason = assessment.reason
                else:
                    self.state = CaptureState.HOLDING
                    assert self._hold_since is not None
                    held = observed_at - self._hold_since
                    if not strict_gesture:
                        reason = "Maintaining gesture, waiting for strict pose"
                    if strict_gesture and held >= config.HOLD_DURATION_SECONDS:
                        self.state = CaptureState.CAPTURED
                        self.capture_count += 1
                        event = CaptureEvent(
                            self.capture_count, now, composition, held, classification,
                        )
                        self._confirm_until = now + config.CAPTURE_CONFIRM_SECONDS
                        self._clear_attempt()

        confirming = self._confirm_until is not None and isfinite(now) and now < self._confirm_until
        return CaptureUpdate(
            self.state, self.state in (CaptureState.FRAMING, CaptureState.HOLDING, CaptureState.CAPTURED)
            or (self._waiting and valid), fresh, held, min(held / config.HOLD_DURATION_SECONDS, 1.0),
            released, self.capture_count, reason, self._reference if not self._waiting else None,
            assessment, retained, confirming, event, classification, eligible,
        )
