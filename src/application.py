"""Single-threaded native webcam preview lifecycle."""

from collections.abc import Callable
from collections import Counter
from dataclasses import replace
import logging
from time import perf_counter

import config
from src.artwork_inventory import load_inventory
from src.artwork_manager import ArtworkManager
from src.camera import Camera, orient_camera_frame
from src.diagnostics import FrameMetrics
from src.framing import FramingContinuity
from src.gesture_detector import evaluate_hand
from src.hand_tracker import HandTracker
from src.locked_artwork import ArtworkReveal
from src.performance import PerformanceProfile
from src.renderer import LiveWindow
from src.smoothing import RectangleSmoother
from src.stability import Composition
from src.state_machine import CaptureMachine
from src.visual_style import IDLE_CUE, MODE_KEY_REPEAT_SECONDS


def _report(message: str) -> None:
    logging.info(message)
    print(message, flush=True)


def run(
    settings: config.CameraSettings, *, clock: Callable[[], float] = perf_counter, profile: bool = False,
) -> None:
    timings = PerformanceProfile(clock(), settings.fps) if profile else None
    diagnostics_enabled = config.DEBUG_MODE
    presentation = False
    mode_keys: dict[int, float] = {}
    diagnostic_lines: tuple[str, ...] = ()
    artwork_lines: tuple[str, ...] = ()
    refresh_at = 0.0
    metrics: FrameMetrics | None = None
    frame_size = None
    smoother = RectangleSmoother(enabled=config.SMOOTHING_ENABLED)
    capture_machine = CaptureMachine()
    continuity = FramingContinuity()
    inventory_started = clock() if timings is not None else 0.0
    inventory = load_inventory()
    counts = Counter(asset.category for asset in inventory.eligible)
    library_line = f"Personal: {counts['albums']} albums | {counts['movies']} movies | {counts['television']} TV"
    record = timings.record if timings is not None else None
    reveal = ArtworkReveal(ArtworkManager(inventory, record=record, clock=clock), record=record, clock=clock)
    if timings is not None:
        timings.record("Artwork inventory initialization", clock() - inventory_started)
    for warning in inventory.warnings:
        logging.warning("Artwork inventory: %s", warning)
    if not inventory.eligible:
        logging.warning("No eligible artwork is available. Webcam preview can continue.")

    flip_status = "enabled" if settings.mirror else "disabled"
    _report(f"Requested camera {settings.index}, {settings.width}x{settings.height} at {settings.fps} FPS "
            f"(backend {settings.backend}). Application horizontal flip {flip_status}.")
    try:
        with Camera(settings) as camera, HandTracker(clock=clock) as tracker, LiveWindow() as window:
            metrics = FrameMetrics(clock())
            notice = (IDLE_CUE, metrics.started_at + 3.0)
            if timings is not None:
                timings.record("Camera, model and window ready", metrics.started_at - timings.started_at)
                buffer_size = camera.read_buffer_size()
                buffer_text = f"{buffer_size:g} reported" if buffer_size is not None else "unreported"
                _report(f"Profile camera buffer property ({camera.backend}): {buffer_text}.")
            while True:
                show_diagnostics = diagnostics_enabled and not presentation
                read_started = clock() if timings is not None else 0.0
                frame = camera.read()
                captured_at = clock()
                if timings is not None:
                    timings.mark("Camera read", captured_at)
                    timings.record("Camera read duration", captured_at - read_started)
                height, width = frame.shape[:2]
                if frame_size is None:
                    window.size_to_frame(width, height)
                if (width, height) != frame_size:
                    frame_size = (width, height)
                    fps = camera.read_driver_fps()
                    driver_rate = f"{fps:.2f} FPS" if fps is not None else "unreported"
                    _report(f"Camera {settings.index} ({camera.backend}) negotiated {width}x{height}. "
                            f"Driver rate {driver_rate}.")
                processing_started = clock()
                orient_camera_frame(frame, flip_horizontal=settings.mirror)
                if timings is not None:
                    tracking_started = clock()
                    tracking = tracker.track(frame, captured_at=captured_at, measure_conversion=True)
                else:
                    tracking = tracker.track(frame, captured_at=captured_at)
                tracking_completed = clock()
                if timings is not None:
                    timings.mark("Tracking complete", tracking_completed)
                    timings.record("Orientation", tracking_started - processing_started)
                    timings.record("MediaPipe inference", tracking.inference_seconds)
                    if tracking.conversion_seconds is not None:
                        timings.record("RGB conversion and image wrapper", tracking.conversion_seconds)
                        timings.record(
                            "Tracking overhead and landmark extraction",
                            max(0.0, tracking_completed - tracking_started
                                - tracking.conversion_seconds - tracking.inference_seconds),
                        )
                metrics.record_tracking(tracking.inference_seconds, tracking_completed)
                gestures = ()
                if tracking.hands:
                    gesture_started = clock()
                    gestures = tuple(
                        evaluate_hand(hand, frame_size=frame_size, timestamp_ms=tracking.timestamp_ms)
                        for hand in tracking.hands
                    )
                    gesture_duration = clock() - gesture_started
                    metrics.record_gestures(gesture_duration)
                    if timings is not None:
                        timings.record("Gesture evaluation (hands present)", gesture_duration)
                framing_started = clock() if timings is not None else 0.0
                framing = continuity.evaluate(
                    gestures, frame_size=frame_size, timestamp_ms=tracking.timestamp_ms,
                    observed_at=captured_at,
                    fresh=tracking_completed - captured_at <= config.TRACKING_STALE_TIMEOUT,
                )
                smoothing_started = clock() if timings is not None or show_diagnostics else 0.0
                smoothed = None
                display_framing = framing
                if framing.valid and tracking_completed - captured_at <= config.TRACKING_STALE_TIMEOUT:
                    first, second = framing.corners
                    smoothed = smoother.update(
                        (first.anchor.point, second.anchor.point), (first.role, second.role),
                        frame_size=frame_size, timestamp=captured_at,
                    )
                    if smoothed is None:
                        display_framing = replace(framing, rectangle=None, reason="Invalid smoothing sample")
                else:
                    smoother.reset()
                    if framing.valid:
                        display_framing = replace(framing, rectangle=None, reason="Tracking result too old")
                capture_started = clock()
                smoothing_seconds = capture_started - smoothing_started
                composition = None
                if smoothed is not None:
                    assert framing.raw_rectangle is not None
                    composition = Composition(
                        framing.raw_rectangle, smoothed.rectangle, smoothed.display_bounds, frame_size, smoothed.roles,
                    )
                capture = capture_machine.update(
                    composition, observed_at=captured_at, now=capture_started,
                    available_families=reveal.manager.available_families,
                    strict_gesture=not framing.maintained,
                    allow_visual_grace=len(tracking.hands) < 2,
                    release_observed=framing.fresh and (
                        framing.valid_hand_count < 2 or (bool(framing.corners) and not framing.valid)
                    ),
                )
                if not capture.fresh and smoothed is not None:
                    smoother.reset()
                    smoothed = None
                    display_framing = replace(framing, rectangle=None, reason="Tracking result too old")
                capture_seconds = clock() - capture_started if timings is not None or show_diagnostics else 0.0
                if timings is not None:
                    timings.record("Opposing gesture and rectangle geometry", smoothing_started - framing_started)
                    timings.record("Coordinate smoothing", smoothing_seconds)
                    timings.record("Stability and capture state", capture_seconds)
                candidate = reveal.prepare(capture.event, frame_size) if capture.event is not None else None
                render_started = clock() if timings is not None else 0.0
                candidate = reveal.draw(frame, candidate, measure=show_diagnostics)
                feedback = reveal.feedback()
                if feedback is None and smoothed is None and capture.retained is None and clock() < notice[1]:
                    feedback = notice[0]
                if show_diagnostics:
                    hand_count = len(tracking.hands)
                    refresh_numbers = tracking_completed >= refresh_at
                    if refresh_numbers:
                        diagnostic_lines = (
                            f"Preview {metrics.average_fps:.1f} FPS  |  Tracking {metrics.tracking_fps:.1f} FPS",
                            f"Inference {tracking.inference_seconds * 1000:.2f} ms"
                            f"  |  Processing avg {metrics.average_processing_ms:.2f} ms"
                            f"  |  Age {(tracking_completed - tracking.captured_at) * 1000:.2f} ms"
                            f"  |  Gesture avg {metrics.average_gesture_ms:.3f} ms",
                        )
                        artwork_lines = reveal.diagnostics()
                        refresh_at = tracking_completed + config.DIAGNOSTICS_REFRESH_SECONDS
                    window.show(
                        frame, diagnostics=(f"{width}x{height}  |  Hands {hand_count}", *diagnostic_lines, library_line),
                        tracking=tracking, gestures=gestures, framing=display_framing, refresh_numbers=refresh_numbers,
                        smoothed=smoothed, smoothing_seconds=smoothing_seconds, capture=capture, capture_seconds=capture_seconds,
                        artwork_status=feedback, artwork_diagnostics=artwork_lines,
                    )
                elif smoothed is not None or capture.retained is not None or feedback is not None:
                    window.show(frame, smoothed=smoothed, capture=capture, artwork_status=feedback)
                else:
                    window.show(frame)
                submitted_at = clock()
                if candidate is not None:
                    reveal.submitted(candidate, submitted_at)
                    refresh_at = 0.0
                metrics.record(processing_started, submitted_at)
                key = window.poll_key() & 0xFF
                quitting = key in (ord("q"), ord("Q"), 27) or not window.is_open()
                if timings is not None:
                    ended_at = clock()
                    render_duration = submitted_at - render_started
                    event_duration = ended_at - submitted_at
                    timings.mark("Preview submit", submitted_at, diagnostics=show_diagnostics)
                    mode = "on" if show_diagnostics else "off"
                    timings.record(f"Render and submit (diagnostics {mode})", render_duration)
                    timings.record("Window events", event_duration)
                    processing = submitted_at - processing_started
                    timings.record("Frame processing", processing)
                    lock_mode = "locked" if reveal.locked is not None else "unlocked"
                    timings.record(f"Frame processing ({lock_mode})", processing)
                    if capture.event is not None:
                        timings.record("Capture-event frame processing", processing)
                    timings.record("Read return to preview submit", submitted_at - captured_at)
                    timings.record_cycle(
                        ended_at=ended_at, duration=ended_at - read_started, read=captured_at - read_started,
                        inference=tracking.inference_seconds, render=render_duration, events=event_duration,
                        diagnostics=show_diagnostics,
                    )
                if quitting:
                    break
                if key in (ord("d"), ord("D")) and not presentation:
                    diagnostics_enabled = not diagnostics_enabled
                    refresh_at = 0.0
                mode_key = key | 0x20
                if mode_key in (ord("f"), ord("h")):
                    # HighGUI supplies key presses without key-up events. Suppress a
                    # continuous repeat stream and keep F and H independent.
                    previous_press = mode_keys.get(mode_key, float("-inf"))
                    mode_keys[mode_key] = submitted_at
                    if submitted_at - previous_press >= MODE_KEY_REPEAT_SECONDS:
                        if mode_key == ord("h"):
                            presentation = not presentation
                            window.presentation = presentation
                            refresh_at = 0.0
                        elif not window.toggle_fullscreen():
                            notice = ("Fullscreen unavailable", submitted_at + config.CAPTURE_CONFIRM_SECONDS)
                if key in (ord("r"), ord("R")):
                    capture_machine.reset(gesture_present=smoothed is not None or capture.retained is not None)
                    smoother.reset()
                    continuity.reset()
                    reveal.reset()
                    notice = ("Ready", submitted_at + config.CAPTURE_CONFIRM_SECONDS)
                    refresh_at = 0.0
    finally:
        if timings is not None:
            for line in timings.lines(clock()):
                _report(f"Profile | {line}")
            _report(f"Profile | Artwork presentations {reveal.presented}, failures {reveal.failed}. "
                    f"Decoded cache {reveal.manager.cache.stats}.")
        if metrics is not None and (metrics.frames or metrics.tracking_frames):
            _report(
                f"Preview summary. Submitted frames {metrics.frames}. "
                f"Average display throughput {metrics.average_fps:.2f} FPS. "
                f"Average frame processing {metrics.average_processing_ms:.2f} ms. "
                f"Tracking {metrics.tracking_fps:.2f} FPS across {metrics.tracking_frames} results. "
                f"Inference average {metrics.average_inference_ms:.2f} ms, "
                f"max {metrics.max_inference_seconds * 1000:.2f} ms. "
                f"Gesture evaluation avg {metrics.average_gesture_ms:.3f} ms across "
                f"{metrics.gesture_frames} frames with hands. Capture events {capture_machine.capture_count}. "
                f"Artwork presentations {reveal.presented}, failures {reveal.failed}."
            )
        reveal.reset()
