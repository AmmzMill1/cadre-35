# CADRE / 35 visual presentation

An experiment in gesture and composition.

Frame. Hold. Reveal.

## Preview

| Role | Colour |
|---|---|
| Live rectangle and hold progress | Emerald `#00FF88`, BGR `(136, 255, 0)` |
| Wordmark and primary text | Off-white `#E8E8E8` |
| Tagline and secondary diagnostic rows | Grey `#929292` |
| Text edge and fullscreen bars | Neutral dark `#111111` |

The native preview uses OpenCV's sans-serif stroke type. At 1280 × 720 the upper-left wordmark begins 24 pixels from the edge and is approximately 20 pixels high. The tagline is approximately 11 pixels high. Small text uses an aligned dark edge derived from the same glyph mask. Bounded sprite caches hold text at preview-relative sizes. The current preview resolution scales the margins, text and line weights.

The two-pixel anti-aliased outline follows the computed hand rectangle. Hold progress thickens the bottom edge from left to right only during a fresh, eligible `HOLDING` state. The capture machine supplies the fraction and decides whether a capture occurs. A retained outline from tracking-loss grace carries no progress. Composition labels read `01 / ALBUM`, `02 / POSTER` or `ADJUST FRAME` from the capture classification. The album band is 0.85–1.15 inclusive and the combined movie/TV band is 0.55–0.80 inclusive.

## Reveal and rendering order

1. Orient the camera frame and send it to tracking before drawing into it.
2. Prepare and validate the candidate at the immutable capture coordinates. Submit a frame with the existing content before committing the candidate and starting the reveal clock.
3. Blend the new artwork in place over 200 ms using monotonic time. Matching pixels dissolve directly between the two artworks. The outgoing area beyond the new rectangle dissolves back to the live camera. Later frames copy the new artwork at full opacity with the original NumPy ROI path.
4. Draw the live outline and progress above the artwork. Normal mode adds branding and contextual feedback. Diagnostics add current geometry and bounded, periodically refreshed measurements.
5. Submit the composed frame to the native window. When fullscreen needs letterboxing, fit the composed image as one surface so artwork and gesture coordinates retain the same mapping.

A replacement keeps at most one outgoing prepared image. If another accepted capture interrupts a transition, its outgoing image is the latest accepted lock. The 1.5-second hold and release requirement normally outlast the 200 ms fade. Failed preparation keeps the existing lock. Reset and exit cancel the fade. Artwork uses proportional containment throughout.

## Display modes

Normal mode is windowed at startup and diagnostics are hidden. **F** uses the existing HighGUI window and keeps camera, model, library and capture state live. Unsupported native fullscreen is reported and the preview remains usable. A mismatched viewport uses a reusable neutral letterbox buffer.

**H** hides text and diagnostics while keeping the camera, live frame, progress and locked artwork. Leaving clean mode restores the diagnostic setting from before entry. **D** changes that setting in normal mode. Tap **F** and **H** individually. HighGUI provides key presses, and the app debounces repeat events for those controls.

The preview writes no camera frames. The reproducible visual reference uses a synthetic background, synthetic hands and generated geometric test assets outside the runtime library.
