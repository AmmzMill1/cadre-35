"""Render a live frame and handle the native OpenCV window."""

from dataclasses import dataclass
from functools import lru_cache
import logging
from math import dist

import cv2
import numpy as np
from numpy import ndarray

import config
from config import PREVIEW_MAX_HEIGHT, PREVIEW_MAX_WIDTH, WINDOW_NAME
from src.framing import FramingEvaluation
from src.geometry import Rectangle
from src.gesture_detector import GestureEvaluation
from src.hand_tracker import FINGERTIPS, HAND_CONNECTIONS, TrackingFrame
from src.smoothing import SmoothedFrame
from src.state_machine import CaptureState, CaptureUpdate
from src import visual_style as style

# HighGUI raises StsNullPtr when a Win32 window has already been destroyed.
_NO_WINDOW = -27
_HAND_LABEL_SCALE = 0.48
_GESTURE_SPACING = 19


_FONT = cv2.FONT_HERSHEY_SIMPLEX
_TEXT_PAD = 3
_TEXT_EDGE = np.ones((3, 3), dtype=np.uint8)


@lru_cache(maxsize=128)
def _text_size(text: str, scale: float) -> tuple[tuple[int, int], int]:
    return cv2.getTextSize(text, _FONT, scale, 1)


@lru_cache(maxsize=128)
def _text_sprite(text: str, scale: float, color: tuple[int, int, int]) -> tuple[ndarray, ndarray, int]:
    # Derive the dark edge from the same glyph mask to keep the fill and edge aligned.
    (width, height), descent = _text_size(text, scale)
    baseline = height + _TEXT_PAD
    glyph = np.zeros((baseline + descent + _TEXT_PAD, width + 2 * _TEXT_PAD), dtype=np.uint8)
    cv2.putText(glyph, text, (_TEXT_PAD, baseline), _FONT, scale, 255, 1, cv2.LINE_AA)
    edge = cv2.dilate(glyph, _TEXT_EDGE)
    opacity = glyph[:, :, None].astype(np.float32) / 255
    sprite = np.rint(np.asarray(style.DARK) * (1 - opacity) + np.asarray(color) * opacity).astype(np.uint8)
    return sprite, edge, baseline


def _label(
    frame: ndarray, text: str, location: tuple[int, int], scale: float,
    *, color: tuple[int, int, int] = style.OFF_WHITE,
) -> None:
    sprite, mask, baseline = _text_sprite(text[:160], scale, color)
    x, y = location[0] - _TEXT_PAD, location[1] - baseline
    height, width = frame.shape[:2]
    left, top = max(0, x), max(0, y)
    right, bottom = min(width, x + sprite.shape[1]), min(height, y + sprite.shape[0])
    if left < right and top < bottom:
        area = (slice(top - y, bottom - y), slice(left - x, right - x))
        cv2.copyTo(sprite[area], mask[area], frame[top:bottom, left:right])


def _status(value: bool | None, good: str, rejected: str) -> str:
    if value is None:
        return "--"
    return good if value else rejected


@dataclass(frozen=True, slots=True)
class DiagnosticNumbers:
    angles: tuple[tuple[str | None, str], ...] = ()
    dimensions: str = ""
    corners: tuple[tuple[str, str], ...] = ()
    smoothing: str = ""

    @classmethod
    def sample(
        cls, gestures: tuple[GestureEvaluation, ...], framing: FramingEvaluation | None,
        smoothed: SmoothedFrame | None = None, smoothing_seconds: float = 0.0,
        *, include_composition: bool = True,
    ) -> "DiagnosticNumbers":
        angles = tuple(
            (gesture.handedness, "--" if gesture.thumb_index_angle is None else f"{gesture.thumb_index_angle:.0f} deg")
            for gesture in gestures
        )
        rectangle = framing.rectangle if framing else None
        dimensions = ""
        if rectangle is not None:
            display = smoothed.display_bounds if smoothed is not None else rectangle
            dimensions = f"  |  {rectangle.width:.0f}x{rectangle.height:.0f}"
            if include_composition:
                dimensions += f"  |  {display.aspect_ratio:.2f} {display.composition}"
        corners = tuple(
            (corner.role, f"{corner.anchor.point[0]:.0f},{corner.anchor.point[1]:.0f}")
            for corner in framing.corners
        ) if framing else ()
        smoothing = ""
        if framing is not None and framing.raw_rectangle is not None and smoothed is not None:
            raw = framing.raw_rectangle
            filtered = smoothed.rectangle
            offset = max(dist(source.anchor.point, point) for source, point in zip(framing.corners, smoothed.corners))
            speed1, speed2 = smoothed.speeds
            alpha1, alpha2 = smoothed.alphas
            dimensions += f"  |  Smooth {filtered.width:.0f}x{filtered.height:.0f}"
            smoothing = (
                f"Raw {raw.width:.0f}x{raw.height:.0f} | V {speed1:.2f}/{speed2:.2f} diag/s"
                f" | A {alpha1:.2f}/{alpha2:.2f} | Offset {offset:.1f}px | {smoothing_seconds * 1000:.3f} ms"
            )
        return cls(angles, dimensions, corners, smoothing)

    def angle(self, slot: int, handedness: str | None) -> str:
        if slot < len(self.angles) and self.angles[slot][0] == handedness:
            return self.angles[slot][1]
        return "--"


def _draw_gestures(
    frame: ndarray, gestures: tuple[GestureEvaluation, ...], baseline: int, numbers: DiagnosticNumbers,
    scale: float, margin: int, spacing: int,
) -> int:
    for index, gesture in enumerate(gestures, 1):
        side = f"{gesture.handedness} hand" if gesture.handedness else f"Hand {index}"
        state = "VALID" if gesture.valid else "INVALID"
        color = (125, 220, 160) if gesture.valid else (145, 165, 245)
        angle = numbers.angle(index - 1, gesture.handedness) if gesture.thumb_index_angle is not None else "--"
        _label(frame, f"{side}  |  L SHAPE: {state}  |  Angle {angle}", (margin, baseline), 0.5 * scale, color=color)
        baseline += spacing
        index_state = _status(gesture.index.extended if gesture.index else None, "extended", "short/bent")
        thumb_state = _status(gesture.thumb.extended if gesture.thumb else None, "extended", "short/bent")
        others_state = _status(gesture.remaining_ok, "relaxed", "extended")
        _label(frame, f"Index {index_state}  |  Thumb {thumb_state}  |  Others {others_state}",
               (margin, baseline), 0.46 * scale)
        baseline += spacing
        if gesture.reasons:
            detail = " / ".join(gesture.reasons[:3])
            _label(frame, detail, (margin, baseline), 0.46 * scale)
            baseline += spacing
        baseline += round(4 * scale)
    return baseline


def _draw_hands(frame: ndarray, tracking: TrackingFrame, *, first_label_baseline: int) -> None:
    height, width = frame.shape[:2]
    scale = style.preview_scale(width, height)
    next_baseline = first_label_baseline
    for hand in tracking.hands:
        for start, end in HAND_CONNECTIONS:
            cv2.line(frame, hand.pixels[start], hand.pixels[end], (100, 212, 220), 1, cv2.LINE_AA)
        anchor = None
        for index, (x, y) in enumerate(hand.pixels):
            if 0 <= x < width and 0 <= y < height:
                if anchor is None:
                    anchor = (x, y)
                tip = index in FINGERTIPS
                color = (245, 245, 245) if tip else (100, 212, 220)
                radius = max(2, round(4 * scale)) if tip else max(1, round(2 * scale))
                cv2.circle(frame, (x, y), radius, color, cv2.FILLED, cv2.LINE_AA)
        if anchor is not None:
            handedness = hand.anatomical_handedness(swap=config.SWAP_HANDEDNESS)
            text = f"{handedness} hand" if handedness else "Hand"
            if hand.handedness_score is not None:
                text += f" {hand.handedness_score:.0%}"
            font_scale = _HAND_LABEL_SCALE * scale
            (text_width, text_height), baseline = _text_size(text, font_scale)
            x = min(anchor[0] + 6, max(0, width - text_width - 4))
            y = max(anchor[1] - 8, next_baseline, text_height + 3)
            if y + baseline + 3 < height:
                _label(frame, text, (x, y), font_scale)
                next_baseline = y + text_height + baseline + 4


def draw_live_rectangle(frame: ndarray, rectangle: Rectangle) -> None:
    scale = style.preview_scale(frame.shape[1], frame.shape[0])
    cv2.rectangle(
        frame, (round(rectangle.left), round(rectangle.top)), (round(rectangle.right), round(rectangle.bottom)),
        style.EMERALD, thickness=max(1, round(style.OUTLINE_WEIGHT * scale)), lineType=cv2.LINE_AA,
    )


def _draw_capture_progress(frame: ndarray, bounds: Rectangle, progress: float) -> None:
    if progress <= 0 or frame.shape[0] < 3:
        return
    y = min(frame.shape[0] - 1, round(bounds.bottom))
    left, right = round(bounds.left), round(bounds.right)
    # The outline always shows the full width. Keep the thicker segment short of
    # the far corner even when a near-complete fraction rounds up to it.
    scale = style.preview_scale(frame.shape[1], frame.shape[0])
    weight = max(2, round(style.PROGRESS_WEIGHT * scale))
    end = min(right - weight - 1, int(left + (right - left) * progress))
    if end <= left:
        return
    cv2.line(
        frame, (left, y), (end, y), style.EMERALD, weight, cv2.LINE_AA,
    )


def _draw_presentation(
    frame: ndarray, outline: Rectangle | None, capture: CaptureUpdate | None,
    artwork_status: str | None, *, diagnostics: bool,
) -> None:
    height, width = frame.shape[:2]
    scale = style.preview_scale(width, height)
    margin = round(style.MARGIN * scale)
    _label(frame, style.WORDMARK, (margin, round(44 * scale)), style.WORDMARK_SCALE * scale)
    _label(frame, style.TAGLINE, (margin, round(65 * scale)), style.TAGLINE_SCALE * scale, color=style.MUTED)
    if artwork_status:
        size, _ = _text_size(artwork_status, style.LABEL_SCALE * scale)
        color = style.EMERALD if artwork_status == "Revealed" else style.OFF_WHITE
        _label(frame, artwork_status, (max(margin, width - size[0] - margin), round(44 * scale)),
               style.LABEL_SCALE * scale, color=color)
    if outline is None or capture is None or not capture.fresh or capture.retained is not None:
        return
    label = {"Square": "01 / ALBUM", "Portrait": "02 / POSTER"}.get(capture.classification, "ADJUST FRAME")
    if capture.state is CaptureState.HOLDING and capture.eligible:
        label += "   Hold"
    elif capture.classification != "Unsupported" and capture.reason and capture.reason.startswith("No personal"):
        label += "   Artwork unavailable"
    label_scale = style.LABEL_SCALE * scale
    (text_width, text_height), descent = _text_size(label, label_scale)
    gap = max(4, round(8 * scale))
    x = max(gap, min(round(outline.left), width - text_width - gap))
    y = round(outline.top) - gap
    # At the top of the image, place the label just below the rectangle. Reserve
    # the left diagnostic column for technical rows when it is visible.
    safe_top = round(74 * scale)
    if y - text_height < safe_top:
        y = round(outline.bottom) + text_height + gap
        if y > height - descent - gap:
            y = max(safe_top, round(outline.top) + gap) + text_height
    if diagnostics:
        x = max(x, width - text_width - margin)
    y = max(round(78 * scale), min(y, height - descent - gap))
    _label(frame, label, (x, y), label_scale)


def _capture_numbers(capture: CaptureUpdate, capture_seconds: float) -> tuple[str, ...]:
    lines = [
        f"Hold {capture.hold_seconds:.2f}/{config.HOLD_DURATION_SECONDS:.2f}s"
        f" | {capture.progress:.0%} | Release {capture.release_seconds:.2f}s | {capture_seconds * 1000:.3f} ms",
    ]
    if capture.reference is not None:
        reference = capture.reference.bounds
        lines.append(f"Reference {reference.left:.0f},{reference.top:.0f}  {reference.width:.0f}x{reference.height:.0f}")
    if capture.assessment is not None and capture.assessment.raw and capture.assessment.smoothed:
        for label, value in (("Raw", capture.assessment.raw), ("Smooth", capture.assessment.smoothed)):
            lines.append(
                f"{label} centre {value.center_x:.1f},{value.center_y:.1f}px"
                f" | W/H {value.width_fraction:.1%}/{value.height_fraction:.1%}"
                f" | Corner {value.corner_pixels:.1f}px ref"
            )
    return tuple(lines)


def _draw_framing_diagnostics(
    frame: ndarray, framing: FramingEvaluation, baseline: int, numbers: DiagnosticNumbers,
    scale: float, margin: int, spacing: int,
) -> None:
    height, width = frame.shape[:2]
    positions = []
    for corner in framing.corners:
        x, y = map(round, corner.anchor.point)
        position = next((value for role, value in numbers.corners if role == corner.role), "--")
        positions.append(f"{corner.role} {position}" + ("*" if corner.anchor.used_fallback else ""))
        if 0 <= x < width and 0 <= y < height:
            cv2.circle(frame, (x, y), max(1, round(4 * scale)), (235, 200, 85), cv2.FILLED, cv2.LINE_AA)

    status = f"L shapes {framing.valid_hand_count}/2  |  Opposing "
    rectangle = framing.rectangle
    if rectangle is None:
        status += f"invalid  |  {framing.reason}"
    else:
        status += "valid" + numbers.dimensions
    _label(frame, status, (margin, baseline), 0.46 * scale)
    if positions:
        _label(frame, "  |  ".join(positions), (margin, baseline + spacing), 0.46 * scale)


class LiveWindow:
    def __init__(self) -> None:
        self._numbers = DiagnosticNumbers()
        self._capture_numbers: tuple[str, ...] = ()
        self._capture_shape: tuple | None = None
        self.presentation = False
        self.fullscreen = False
        self._fullscreen_viewport: tuple[int, int] | None = None
        self._windowed_viewport: tuple[int, int, int, int] | None = None
        self._letterbox: ndarray | None = None

    def toggle_fullscreen(self) -> bool:
        requested = cv2.WINDOW_NORMAL if self.fullscreen else cv2.WINDOW_FULLSCREEN
        try:
            if requested == cv2.WINDOW_FULLSCREEN:
                self._windowed_viewport = cv2.getWindowImageRect(WINDOW_NAME)
            cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, requested)
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN) != requested:
                logging.warning("Fullscreen is unavailable on the current OpenCV window backend.")
                return False
            if requested == cv2.WINDOW_FULLSCREEN:
                try:
                    _, _, width, height = cv2.getWindowImageRect(WINDOW_NAME)
                    if width <= 0 or height <= 0:
                        raise ValueError("Empty fullscreen viewport")
                except (cv2.error, ValueError):
                    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
                    raise
                self._fullscreen_viewport = width, height
            else:
                self._fullscreen_viewport = None
                self._letterbox = None
        except (cv2.error, ValueError):
            logging.warning("Fullscreen is unavailable on the current OpenCV window backend.")
            return False
        self.fullscreen = not self.fullscreen
        if not self.fullscreen and self._windowed_viewport is not None:
            try:
                x, y, width, height = self._windowed_viewport
                # Win32 can return a minimized restore rectangle after fullscreen.
                restored_x, restored_y, restored_width, restored_height = cv2.getWindowImageRect(WINDOW_NAME)
                if (min(restored_x, restored_y) < -30_000
                        or (restored_width, restored_height) != (width, height)):
                    cv2.resizeWindow(WINDOW_NAME, width, height)
                    cv2.moveWindow(WINDOW_NAME, x, y)
            except cv2.error:
                logging.warning("OpenCV could not restore the previous preview window placement.")
            self._windowed_viewport = None
        return True

    def _submit(self, frame: ndarray) -> None:
        if self._fullscreen_viewport is not None:
            width, height = self._fullscreen_viewport
            rows, cols = frame.shape[:2]
            if abs(width * rows - height * cols) > max(rows, cols):
                # Fit the already annotated preview into a single reusable canvas.
                # Bound the canvas to the input pixel budget irrespective of monitor size.
                canvas_scale = min(1.0, (rows * cols / (width * height)) ** 0.5)
                width, height = max(1, round(width * canvas_scale)), max(1, round(height * canvas_scale))
                shape = (height, width, 3)
                if self._letterbox is None or self._letterbox.shape != shape:
                    self._letterbox = np.full(shape, style.DARK, dtype=np.uint8)
                fit = min(width / cols, height / rows)
                fitted_width, fitted_height = max(1, round(cols * fit)), max(1, round(rows * fit))
                x, y = (width - fitted_width) // 2, (height - fitted_height) // 2
                destination = self._letterbox[y:y + fitted_height, x:x + fitted_width]
                cv2.resize(frame, (fitted_width, fitted_height), dst=destination, interpolation=cv2.INTER_LINEAR)
                frame = self._letterbox
        cv2.imshow(WINDOW_NAME, frame)

    def __enter__(self) -> "LiveWindow":
        try:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        except BaseException:
            self.close()
            raise
        return self

    def size_to_frame(self, width: int, height: int) -> None:
        scale = min(1.0, PREVIEW_MAX_WIDTH / width, PREVIEW_MAX_HEIGHT / height)
        cv2.resizeWindow(WINDOW_NAME, max(1, round(width * scale)), max(1, round(height * scale)))

    def show(
        self, frame: ndarray, *, diagnostics: tuple[str, ...] = (),
        tracking: TrackingFrame | None = None, gestures: tuple[GestureEvaluation, ...] = (),
        framing: FramingEvaluation | None = None, refresh_numbers: bool = True,
        smoothed: SmoothedFrame | None = None, smoothing_seconds: float = 0.0,
        capture: CaptureUpdate | None = None, capture_seconds: float = 0.0,
        artwork_status: str | None = None, artwork_diagnostics: tuple[str, ...] = (),
    ) -> None:
        # Draw onto the already oriented frame in screen coordinates.
        if self.presentation:
            diagnostics = ()
            tracking = None
            gestures = ()
            artwork_diagnostics = ()
        raw_display = framing.rectangle if framing is not None else None
        if (diagnostics and config.DIAGNOSTICS_SHOW_RAW_RECTANGLE
                and smoothed is not None and raw_display is not None and raw_display != smoothed.display_bounds):
            cv2.rectangle(
                frame, (round(raw_display.left), round(raw_display.top)),
                (round(raw_display.right), round(raw_display.bottom)), (230, 185, 75),
                thickness=1, lineType=cv2.LINE_AA,
            )
        outline = smoothed.display_bounds if smoothed is not None else raw_display
        if capture is not None and capture.retained is not None and outline is None:
            outline = capture.retained
        if diagnostics and config.DIAGNOSTICS_SHOW_STABILITY_REFERENCE and capture is not None and capture.reference:
            reference = capture.reference.bounds
            cv2.rectangle(frame, (round(reference.left), round(reference.top)),
                          (round(reference.right), round(reference.bottom)), (185, 185, 185), 1, cv2.LINE_AA)
        if outline is not None:
            draw_live_rectangle(frame, outline)
            if capture is not None and capture.state is CaptureState.HOLDING and capture.fresh and capture.eligible:
                _draw_capture_progress(frame, outline, capture.progress)
        if self.presentation:
            self._submit(frame)
            return
        _draw_presentation(frame, outline, capture, artwork_status, diagnostics=bool(diagnostics))
        if not diagnostics:
            self._submit(frame)
            return
        if refresh_numbers:
            self._numbers = DiagnosticNumbers.sample(
                gestures, framing, smoothed, smoothing_seconds, include_composition=capture is None,
            )
        capture_shape = (capture.state, capture.classification, capture.eligible,
                         capture.reference is not None, capture.assessment is not None) if capture else None
        if refresh_numbers or capture_shape != self._capture_shape:
            self._capture_numbers = _capture_numbers(capture, capture_seconds) if capture else ()
            self._capture_shape = capture_shape
        smoothing_line = self._numbers.smoothing if smoothed is not None else ""
        scale = style.preview_scale(frame.shape[1], frame.shape[0])
        margin = round(style.MARGIN * scale)
        spacing = round(_GESTURE_SPACING * scale)
        detail_scale = 0.46 * scale
        diagnostic_top = round(style.DIAGNOSTIC_TOP * scale)
        header_spacing = round(style.DIAGNOSTIC_SPACING * scale)
        first_baseline = diagnostic_top + len(diagnostics) * header_spacing
        if tracking is not None:
            # Keep wrist labels clear of the diagnostic rows. Draw text after the skeleton.
            gesture_rows = sum(2 + bool(gesture.reasons) for gesture in gestures)
            label_baseline = first_baseline + gesture_rows * spacing + round(4 * scale) * len(gestures)
            if framing is not None:
                label_baseline += (1 + bool(framing.corners) + bool(smoothing_line)) * spacing
            if capture is not None:
                label_baseline += (1 + len(self._capture_numbers)) * spacing
            label_baseline += len(artwork_diagnostics) * spacing
            _draw_hands(frame, tracking, first_label_baseline=label_baseline)
        for index, line in enumerate(diagnostics):
            _label(frame, line, (margin, diagnostic_top + index * header_spacing), 0.52 * scale,
                   color=style.OFF_WHITE if index == 0 else style.MUTED)
        if gestures:
            first_baseline = _draw_gestures(frame, gestures, first_baseline, self._numbers, scale, margin, spacing)
        if framing is not None:
            _draw_framing_diagnostics(frame, framing, first_baseline, self._numbers, scale, margin, spacing)
            first_baseline += (1 + bool(framing.corners)) * spacing
            if smoothing_line:
                _label(frame, smoothing_line, (margin, first_baseline), detail_scale)
                first_baseline += spacing
        if capture is not None:
            freshness = "fresh" if capture.fresh else "stale"
            activation = "active" if capture.activated else "inactive"
            status = capture.reason or ("stable" if capture.activated else "ready")
            ratio = f"{outline.aspect_ratio:.2f} " if outline is not None else ""
            eligibility = "eligible" if capture.eligible else "ineligible"
            if capture.retained is not None:
                status += " (visual grace)"
            _label(
                frame, f"{ratio}{capture.classification} | {eligibility} | {capture.state.value} | {freshness}"
                f" | {activation} | {status} | Captures {capture.capture_count}",
                (margin, first_baseline), detail_scale,
            )
            for line in self._capture_numbers:
                first_baseline += spacing
                _label(frame, line, (margin, first_baseline), detail_scale)
            first_baseline += spacing
        for index, line in enumerate(artwork_diagnostics):
            _label(frame, line, (margin, first_baseline + index * spacing), detail_scale)
        self._submit(frame)

    def poll_key(self) -> int:
        return cv2.pollKey()

    def is_open(self) -> bool:
        try:
            return cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) > 0
        except cv2.error as error:
            if error.code == _NO_WINDOW:
                return False
            raise

    def close(self) -> None:
        try:
            cv2.destroyWindow(WINDOW_NAME)
        except cv2.error as error:
            if error.code != _NO_WINDOW:
                logging.debug("OpenCV reported an error while destroying the preview window.", exc_info=True)

    def __exit__(self, *_exception: object) -> None:
        self.close()
