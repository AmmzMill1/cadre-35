"""Deterministic checks for bounded preview profiling."""

import pytest

from src.performance import LatencySamples, PerformanceProfile


def test_ring_percentiles_and_session_mean_and_max_are_distinct():
    samples = LatencySamples(capacity=4)
    for milliseconds in (100, 1, 2, 3, 4, 5):
        samples.record(milliseconds / 1000)
    assert sorted(samples.values) == [0.002, 0.003, 0.004, 0.005]
    assert samples.summary() == "n=6 window=4 mean=19.167 median=3.500 p95=5.000 p99=5.000 max=100.000 ms"


def test_profile_reports_stalls_and_resource_samples(monkeypatch):
    memory = iter([(100, 120), (95, 120), (110, 150)])
    monkeypatch.setattr("src.performance.windows_working_set", lambda: next(memory))
    profile = PerformanceProfile(0, 25)
    for now in (0.01, 0.05, 0.25, 0.26):
        profile.mark("Preview submit", now)
    profile.record_cycle(
        ended_at=10, duration=0.22, read=0.01, inference=0.20, render=0.008, events=0.002,
        diagnostics=True,
    )
    lines = "\n".join(profile.lines(11))
    assert "Preview submit: 4 frames, 12.00 FPS" in lines
    assert "max=200.000 ms" in lines
    assert "inference=200.00" in lines
    assert "twice the target period: 1" in lines
    assert "half the target period: 1" in lines
    assert "sensor age: unobservable" in lines


@pytest.mark.parametrize("value", [0, -1, float("nan")])
def test_capture_buffer_nonpositive_values_are_unreported(value, monkeypatch):
    import cv2
    from unittest.mock import Mock
    from config import CameraSettings
    from src.camera import Camera

    capture = Mock()
    capture.get.return_value = value
    monkeypatch.setattr(cv2, "VideoCapture", lambda: capture)
    with Camera(CameraSettings()) as camera:
        assert camera.read_buffer_size() is None
    capture.get.assert_called_once_with(cv2.CAP_PROP_BUFFERSIZE)
    assert all(call.args[0] != cv2.CAP_PROP_BUFFERSIZE for call in capture.set.call_args_list)


def test_mode_intervals_exclude_toggle_boundaries_and_stages_stay_separate(monkeypatch):
    monkeypatch.setattr("src.performance.windows_working_set", lambda: None)
    profile = PerformanceProfile(0, 30)
    for now, enabled in ((0.01, False), (0.04, False), (0.1, True), (0.135, True)):
        profile.mark("Preview submit", now, diagnostics=enabled)
        profile.record_cycle(
            ended_at=now, duration=0.02, read=0.012, inference=0.007,
            render=0.001, events=0.0, diagnostics=enabled,
        )
    assert profile.samples["Preview submit interval"].count == 3
    for mode in ("off", "on"):
        assert profile.samples[f"Preview submit interval (diagnostics {mode})"].count == 1
        assert profile.samples[f"Window events (diagnostics {mode})"].count == 2
        assert profile.samples[f"Camera read (diagnostics {mode})"].count == 2
        assert profile.samples[f"MediaPipe inference (diagnostics {mode})"].count == 2
