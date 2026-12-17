# CADRE / 35 architecture

## Runtime boundary

```mermaid
flowchart LR
    Camera["Local camera through OpenCV"] --> Session["Single preview loop"]
    Model["Local MediaPipe model"] --> Session
    Library["Personal Artwork Library"] --> Session
    Session --> Window["Native HighGUI window"]
```

| Area | Modules |
|---|---|
| Bootstrap and camera lifecycle | `main.py`, `config.py`, `src/application.py`, `src/camera.py` |
| Tracking and rectangle geometry | `src/hand_tracker.py`, `src/gesture_detector.py`, `src/framing.py`, `src/geometry.py` |
| Stability and capture | `src/smoothing.py`, `src/stability.py`, `src/state_machine.py` |
| Local artwork | `src/personal_library.py`, `src/artwork_inventory.py`, `src/artwork_manager.py`, `src/artwork_images.py` |
| Display and instrumentation | `src/locked_artwork.py`, `src/renderer.py`, `src/visual_style.py`, `src/diagnostics.py`, `src/performance.py` |

Runtime starts one camera, one CPU Hand Landmarker in VIDEO mode, and one native window. Nested context managers release them when the loop finishes or setup fails. The setup and import tools run explicitly from the shell. Provider identifiers in the historical catalog support archived regression tests. The runtime artwork source is the personal index. A local archived manifest, when present, can exclude duplicate bytes but never contributes candidates.

## Per-frame processing

```mermaid
flowchart LR
    Frame["Read and orient camera frame"] --> Infer["Convert BGR to RGB and infer landmarks"]
    Infer --> Gesture["Validate L poses, pair corners, and smooth geometry"]
    Gesture --> Capture["Check timestamp, stability, and eligibility"]
    Capture --> Render["Composite artwork and UI, submit preview, and poll keys"]
```

The oriented camera frame reaches inference before any artwork or UI is drawn. Hand observations carry monotonic timestamps and MediaPipe VIDEO timestamps increase across calls. L detection evaluates thumb and index reach, angles, remaining fingers, and projected direction. The pair must point inward at opposite corners. Virtual corner estimation intersects the projected finger axes with a bounded midpoint fallback for unreliable intersections.

Strict geometry starts the gesture. After 100 ms of strict observation, the same pair can briefly use relaxed digit angles for up to 150 ms from the last strict pose, within 18 reference pixels of its corners. Maintained geometry can continue an established hold. A fresh strict sample must confirm capture.

The smoother adapts its response to corner speed and elapsed time. It gives slow motion more damping while reducing lag during deliberate movement. The raw rectangle and smoothed rectangle must both stay stable relative to a fixed hold reference. The clipped raw and displayed ratios must agree on a supported family. Square accepts 0.85–1.15 and portrait accepts 0.55–0.80, inclusive. A brief visual grace period can retain an outline during a hand loss, while stale or ineligible samples interrupt the hold.

## Gesture-to-capture state

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> FRAMING : Strict pair confirmed and family eligible
    FRAMING --> HOLDING : Stable against reference
    HOLDING --> FRAMING : Movement or strict family change sets a new reference
    FRAMING --> IDLE : Ineligible frame or timeout
    HOLDING --> IDLE : Ineligible frame or timeout
    HOLDING --> CAPTURED : Fresh strict frame after 1.5 seconds
    CAPTURED --> WAIT_FOR_RELEASE : Next update
    WAIT_FOR_RELEASE --> IDLE : Fresh release held for 250 ms
```

A capture event contains the immutable display bounds, source preview size, timestamp, and composition. The live outline continues to follow the current gesture. The release gate prevents a held gesture from firing twice. Reset clears artwork and requires release when the gesture is still held.

## Artwork lifecycle

```mermaid
flowchart LR
    Event["Immutable capture"] --> Candidates["Rank matching personal candidates"]
    Candidates --> Fit["Decode, hash-check, and contain-fit"]
    Fit --> Submit["Validate visible ROI and submit preview"]
    Submit --> Lock["Commit lock, dissolve, then copy at full opacity"]
```

Square selects album covers. Portrait selects movie or TV posters. Metadata ranking compares aspect ratios in log space. Recent-history filtering reduces repetition, and seeded weighted choice can make tests deterministic. The decoder checks file hash and dimensions. A decoded LRU is limited to 24 images and 128 MiB. A candidate failure can trigger another attempt within the family. If preparation or preview submission fails, the previously accepted presentation and selection history stay intact.

The prepared snapshot is contained proportionally in the capture rectangle. The renderer retains at most one outgoing prepared buffer for the 200 ms transition. It blends affected image regions in place, then uses a static NumPy ROI copy at exact full opacity. The live outline and hold progress are drawn above locked artwork. Branding, status and diagnostics are optional display layers. Fullscreen fits the final composed surface into the native viewport, preserving camera-to-artwork alignment. Clean presentation hides text without interrupting capture processing.

## Operational constraints

- The preview has no capture frame queue or per-frame image writes. Camera and display delays may exist outside the application.
- Capture preparation is synchronous. A cold decode can make the capture frame slower than the typical preview frame.
- Optional profiling keeps bounded sample windows plus aggregate measurements. Diagnostic text uses bounded sprite caches.
- Runtime requires the saved model. A fresh source folder can start with no personal or archived artwork directory. See the [installation and testing commands](../README.md).
