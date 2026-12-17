"""Presentation palette and dimensions at a 1280 × 720 reference size."""

import config

EMERALD = config.FRAME_OUTLINE_COLOR_BGR
OFF_WHITE = (232, 232, 232)
MUTED = (146, 146, 146)
DARK = (17, 17, 17)

MARGIN = 24
WORDMARK = "CADRE / 35"
TAGLINE = "An experiment in gesture and composition."
IDLE_CUE = "Frame. Hold. Reveal."
WORDMARK_SCALE = 0.88
TAGLINE_SCALE = 0.49
LABEL_SCALE = 0.47
OUTLINE_WEIGHT = 2
PROGRESS_WEIGHT = 3
REVEAL_SECONDS = 0.2
MODE_KEY_REPEAT_SECONDS = 0.65
DIAGNOSTIC_TOP = 94
DIAGNOSTIC_SPACING = 20


def preview_scale(width: int, height: int) -> float:
    # Quantization keeps the text cache stable across minor driver size changes.
    return max(0.25, round(min(width / 1280, height / 720), 2))
