"""Constant-memory webcam performance measurements."""

from dataclasses import dataclass


@dataclass
class FrameMetrics:
    started_at: float
    frames: int = 0
    last_submission: float = 0.0
    processing_seconds: float = 0.0
    tracking_frames: int = 0
    last_tracking: float = 0.0
    inference_seconds: float = 0.0
    max_inference_seconds: float = 0.0
    gesture_frames: int = 0
    gesture_seconds: float = 0.0

    def record(self, processing_started: float, submitted_at: float) -> None:
        self.frames += 1
        self.last_submission = submitted_at
        self.processing_seconds += submitted_at - processing_started

    def record_tracking(self, inference_seconds: float, completed_at: float) -> None:
        self.tracking_frames += 1
        self.last_tracking = completed_at
        self.inference_seconds += inference_seconds
        self.max_inference_seconds = max(self.max_inference_seconds, inference_seconds)

    def record_gestures(self, elapsed: float) -> None:
        self.gesture_frames += 1
        self.gesture_seconds += elapsed

    @property
    def average_gesture_ms(self) -> float:
        return 1000 * self.gesture_seconds / self.gesture_frames if self.gesture_frames else 0.0

    @property
    def tracking_fps(self) -> float:
        elapsed = self.last_tracking - self.started_at
        return self.tracking_frames / elapsed if elapsed > 0 else 0.0

    @property
    def average_inference_ms(self) -> float:
        return 1000 * self.inference_seconds / self.tracking_frames if self.tracking_frames else 0.0

    @property
    def average_fps(self) -> float:
        elapsed = self.last_submission - self.started_at
        return self.frames / elapsed if elapsed > 0 else 0.0

    @property
    def average_processing_ms(self) -> float:
        return 1000 * self.processing_seconds / self.frames if self.frames else 0.0
