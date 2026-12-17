"""Hardware-free tests for the Phase 02 capture and preview lifecycle."""

from unittest.mock import Mock, call

import cv2
import numpy as np
import pytest

import config
from main import main
from src.application import run
from src.camera import Camera, CameraError
from src.diagnostics import FrameMetrics
from src.hand_tracker import TrackingFrame


@pytest.fixture
def tracker_stub(monkeypatch):
    tracker = Mock()
    tracker.track.side_effect = lambda frame, *, captured_at: (
        TrackingFrame((), captured_at, int(captured_at * 1000), 0.001)
    )
    context = Mock()
    context.__enter__ = Mock(return_value=tracker)
    context.__exit__ = Mock(return_value=False)
    monkeypatch.setattr("src.application.HandTracker", Mock(return_value=context))
    return tracker


@pytest.fixture
def video_device(monkeypatch, tracker_stub):
    capture = Mock()
    capture.open.return_value = True
    capture.getBackendName.return_value = "MSMF"
    capture.get.return_value = 29.97
    capture.set.return_value = True
    capture.read.side_effect = lambda: (True, np.zeros((360, 640, 3), dtype=np.uint8))
    monkeypatch.setattr(cv2, "VideoCapture", Mock(return_value=capture))
    return capture


@pytest.fixture
def highgui(monkeypatch):
    methods = {
        "namedWindow": Mock(),
        "resizeWindow": Mock(),
        "imshow": Mock(),
        "putText": Mock(),
        "pollKey": Mock(return_value=ord("q")),
        "getWindowProperty": Mock(return_value=1.0),
        "destroyWindow": Mock(),
    }
    for name, method in methods.items():
        monkeypatch.setattr(cv2, name, method)
    return methods


def test_requested_camera_settings_and_actual_frame_size(video_device, highgui, capsys):
    run(config.CameraSettings(index=2, width=1280, height=720, fps=25, backend="dshow"))
    video_device.open.assert_called_once_with(2, cv2.CAP_DSHOW)
    assert video_device.set.call_args_list == [
        call(cv2.CAP_PROP_FRAME_WIDTH, 1280), call(cv2.CAP_PROP_FRAME_HEIGHT, 720), call(cv2.CAP_PROP_FPS, 25),
    ]
    highgui["resizeWindow"].assert_called_once_with(config.WINDOW_NAME, 640, 360)
    assert highgui["imshow"].call_args.args[1].shape == (360, 640, 3)
    output = capsys.readouterr().out
    assert "Requested camera 2, 1280x720 at 25 FPS" in output
    assert "negotiated 640x360" in output
    assert "Driver rate 29.97 FPS" in output
    assert "Submitted frames 1" in output
    video_device.release.assert_called_once_with()
    highgui["destroyWindow"].assert_called_once_with(config.WINDOW_NAME)


def test_unsupported_camera_configuration_uses_negotiated_mode(video_device, highgui, capsys):
    video_device.set.return_value = False
    video_device.get.return_value = float("nan")
    run(config.CameraSettings())
    assert "negotiated 640x360. Driver rate unreported" in capsys.readouterr().out
    highgui["imshow"].assert_called_once()


@pytest.mark.parametrize("status", [False, cv2.error("device backend failed")])
def test_unavailable_camera_released_without_opening_window(video_device, highgui, capsys, status):
    if isinstance(status, Exception):
        video_device.open.side_effect = status
    else:
        video_device.open.return_value = status
    assert main([]) == 1
    assert "Check Windows camera access" in capsys.readouterr().err
    video_device.release.assert_called_once_with()
    highgui["namedWindow"].assert_not_called()


def test_camera_returns_raw_frame_without_mirroring(video_device):
    original = np.arange(18, dtype=np.uint8).reshape((2, 3, 3))
    video_device.read.side_effect = None
    video_device.read.return_value = (True, original)
    with Camera(config.CameraSettings()) as camera:
        assert camera.read() is original


@pytest.mark.parametrize("driver_mirrors", [True, False])
def test_driver_orientation_produces_same_preview_coordinates(video_device, highgui, monkeypatch, driver_mirrors):
    # First row represents a right-hand marker moving right. The second row
    # has a different pattern to catch any vertical reversal.
    expected = []
    for column in (3, 4, 2):
        frame = np.zeros((2, 6), dtype=np.uint8)
        frame[0, column] = 120
        frame[1, 0] = 50
        expected.append(frame)
    delivered_frames = [(frame if driver_mirrors else frame[:, ::-1]).copy() for frame in expected]
    video_device.read.side_effect = [(True, frame) for frame in delivered_frames]
    highgui["pollKey"].side_effect = [-1, -1, ord("q")]
    flip = Mock(wraps=cv2.flip)
    monkeypatch.setattr(cv2, "flip", flip)

    run(config.CameraSettings(mirror=not driver_mirrors))

    assert flip.call_count == (0 if driver_mirrors else len(expected))
    for frame, submission in zip(delivered_frames, highgui["imshow"].call_args_list, strict=True):
        assert submission.args[1] is frame
    np.testing.assert_array_equal(delivered_frames, expected)


def test_preview_drawing_is_not_flipped(video_device, highgui, monkeypatch):
    raw = np.zeros((3, 6, 3), dtype=np.uint8)
    raw[2, 1] = (0, 128, 255)
    video_device.read.side_effect = [(True, raw)]

    def draw(frame, *_args, **_kwargs):
        frame[0, 0] = (255, 0, 0)

    monkeypatch.setattr("src.renderer._label", draw)
    run(config.CameraSettings(mirror=True))

    assert tuple(raw[2, 4]) == (0, 128, 255)
    assert tuple(raw[0, 0]) == (255, 0, 0)
    assert tuple(raw[0, -1]) == (0, 0, 0)


def test_diagnostics_toggle_from_off_to_on_and_back(video_device, highgui, monkeypatch):
    label = Mock()
    monkeypatch.setattr("src.renderer._label", label)
    highgui["pollKey"].side_effect = [ord("d"), ord("D"), ord("q")]
    run(config.CameraSettings())
    labels = [call.args[1] for call in label.call_args_list]
    assert labels.count("CADRE / 35") == 3
    assert labels.count("An experiment in gesture and composition.") == 3
    diagnostics = [value for value in labels if value not in {
        "CADRE / 35", "An experiment in gesture and composition.", "Frame. Hold. Reveal.",
    }]
    assert len(diagnostics) == 10
    assert any(value.startswith("Personal:") and "albums" in value and "movies" in value and "TV" in value
               for value in diagnostics)
    assert any("640x360" in value and "Hands" in value for value in diagnostics)
    assert any("Preview" in value and "Tracking" in value for value in diagnostics)
    assert any("Inference" in value and "Age" in value for value in diagnostics)
    assert any("Opposing invalid" in value for value in diagnostics)
    assert any("IDLE" in value and "Captures 0" in value for value in diagnostics)
    rows = [call.args[2][1] for call in label.call_args_list if call.args[1] in diagnostics]
    assert rows == [47, 57, 67, 77, 87, 97, 107, 117, 127, 137]
    assert video_device.read.call_count == 3


def test_numeric_diagnostics_refresh_at_four_hz_and_on_reenable(video_device, highgui, monkeypatch):
    from src.renderer import DiagnosticNumbers
    from unittest.mock import patch

    frame_times = iter([0.01, 0.10, 0.20, 0.29, 0.30, 0.35, 0.40])
    now = 0.0
    read = video_device.read.side_effect
    def read_frame():
        nonlocal now
        now = next(frame_times)
        return read()

    video_device.read.side_effect = read_frame
    highgui["pollKey"].side_effect = [-1, -1, -1, ord("D"), -1, ord("D"), ord("q")]
    monkeypatch.setattr(config, "DEBUG_MODE", True)
    samples = []
    real_sample = DiagnosticNumbers.sample
    def record_sample(*args, **kwargs):
        samples.append(now)
        return real_sample(*args, **kwargs)

    with patch.object(DiagnosticNumbers, "sample", side_effect=record_sample):
        run(config.CameraSettings(), clock=lambda: now)
    assert samples == [0.01, 0.29, 0.40]


@pytest.mark.parametrize("key", [ord("q"), ord("Q"), 27])
def test_quit_controls_stop_after_first_frame(video_device, highgui, key):
    highgui["pollKey"].return_value = key
    run(config.CameraSettings())
    video_device.read.assert_called_once_with()
    video_device.release.assert_called_once_with()
    highgui["destroyWindow"].assert_called_once()


@pytest.mark.parametrize("window_value", [0.0, -1.0, None])
def test_window_close_stops_without_resubmitting_a_frame(video_device, highgui, window_value):
    highgui["pollKey"].return_value = -1
    if window_value is None:
        error = cv2.error("window destroyed")
        error.code = -27
        highgui["getWindowProperty"].side_effect = error
        highgui["destroyWindow"].side_effect = error
    else:
        highgui["getWindowProperty"].return_value = window_value
    run(config.CameraSettings())
    highgui["imshow"].assert_called_once()
    video_device.release.assert_called_once()
    highgui["destroyWindow"].assert_called_once()


@pytest.mark.parametrize("failure", [(False, None), (True, None), cv2.error("device disconnected")])
def test_disconnection_exits_with_error_and_cleans_up(video_device, highgui, capsys, failure):
    highgui["pollKey"].return_value = -1
    video_device.read.side_effect = [(True, np.zeros((2, 3, 3), dtype=np.uint8)), failure]
    assert main([]) == 1
    result = capsys.readouterr()
    assert "stopped supplying frames" in result.err
    assert "Submitted frames 1" in result.out
    video_device.release.assert_called_once()
    highgui["destroyWindow"].assert_called_once()


def test_gui_startup_failure_releases_owned_resources(video_device, highgui):
    highgui["namedWindow"].side_effect = cv2.error("could not create window")
    assert main([]) == 1
    highgui["destroyWindow"].assert_called_once()
    video_device.release.assert_called_once()
    video_device.read.assert_not_called()


@pytest.mark.parametrize("failure, status", [(RuntimeError("renderer error"), 1), (KeyboardInterrupt(), 0)])
def test_exceptions_and_keyboard_interrupt_release_resources(video_device, highgui, failure, status):
    highgui["imshow"].side_effect = failure
    assert main([]) == status
    video_device.release.assert_called_once()
    highgui["destroyWindow"].assert_called_once()


def test_invalid_configuration_fails_before_camera_open(video_device):
    with pytest.raises(SystemExit) as error:
        main(["--camera-index", "-1", "--width", "0"])
    assert error.value.code == 2
    cv2.VideoCapture.assert_not_called()


def test_launch_passes_cli_overrides_to_preview(monkeypatch):
    execute = Mock()
    monkeypatch.setattr("src.application.run", execute)
    assert main(["--camera-index", "3", "--width", "960", "--height", "540", "--fps", "24", "--backend", "msmf"]) == 0
    execute.assert_called_once_with(config.CameraSettings(3, 960, 540, 24, "msmf"))


@pytest.mark.parametrize(("flag", "enabled"), [("--flip", True), ("--no-flip", False)])
def test_launch_passes_explicit_flip_selection(monkeypatch, flag, enabled):
    execute = Mock()
    monkeypatch.setattr("src.application.run", execute)
    assert main([flag]) == 0
    execute.assert_called_once_with(config.CameraSettings(mirror=enabled))


def test_performance_measures_processing_apart_from_capture_and_display_throughput():
    metrics = FrameMetrics(10.0)
    assert metrics.average_fps == metrics.average_processing_ms == 0.0
    metrics.record(10.02, 10.025)
    metrics.record(10.07, 10.08)
    assert metrics.average_fps == pytest.approx(25.0)
    assert metrics.average_processing_ms == pytest.approx(7.5)


def test_profile_preserves_frame_alignment_after_stall_and_cleans_up(
    video_device, tracker_stub, highgui, capsys,
):
    from itertools import count

    frames = [np.full((2, 3, 3), index, dtype=np.uint8) for index in (1, 2, 3)]
    steps = count(1)
    delay = 0.0
    timeline = []

    def clock():
        return next(steps) / 1000 + delay

    def read():
        frame = frames[len(timeline) // 3]
        timeline.append(("read", int(frame[0, 0, 0])))
        return True, frame

    def track(frame, *, captured_at, measure_conversion):
        nonlocal delay
        value = int(frame[0, 0, 0])
        timeline.append(("track", value))
        assert measure_conversion
        if value == 2:
            delay += 0.2
        return TrackingFrame((), captured_at, int(captured_at * 1000), 0.2 if value == 2 else 0.001, 0.0005)

    def show(_name, frame):
        timeline.append(("show", int(frame[0, 0, 0])))

    video_device.read.side_effect = read
    tracker_stub.track.side_effect = track
    highgui["imshow"].side_effect = show
    highgui["pollKey"].side_effect = [ord("d"), ord("D"), 27]
    run(config.CameraSettings(), clock=clock, profile=True)

    assert timeline == [(stage, index) for index in (1, 2, 3) for stage in ("read", "track", "show")]
    assert tracker_stub.track.call_args_list[1].kwargs["captured_at"] < tracker_stub.track.call_args_list[2].kwargs["captured_at"]
    output = capsys.readouterr().out
    assert "MediaPipe inference: n=3" in output
    assert "Opposing gesture and rectangle geometry: n=3" in output
    assert "max=200.000 ms" in output
    assert "Render and submit (diagnostics on): n=1" in output
    assert "Render and submit (diagnostics off): n=2" in output
    video_device.release.assert_called_once_with()
    highgui["destroyWindow"].assert_called_once()


def test_profile_reports_successful_frames_and_releases_on_disconnect(video_device, tracker_stub, highgui, capsys):
    tracker_stub.track.side_effect = None
    tracker_stub.track.return_value = TrackingFrame((), 0.0, 1, 0.001, 0.0003)
    video_device.read.side_effect = [(True, np.zeros((2, 3, 3), dtype=np.uint8)), (False, None)]
    highgui["pollKey"].return_value = -1
    assert main(["--profile"]) == 1
    result = capsys.readouterr()
    assert "Camera read: 1 frames" in result.out
    assert "Full loop: n=1" in result.out
    assert "stopped supplying frames" in result.err
    video_device.release.assert_called_once_with()
    highgui["destroyWindow"].assert_called_once()
