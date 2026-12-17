# Engineering CADRE / 35

CADRE / 35 turns two camera-tracked L gestures into a rectangular selection. The difficult part is deciding when a moving, imperfect gesture expresses a deliberate capture and keeping that decision independent of drawing.

| Engineering problem | Decision and trade-off |
|---|---|
| Hand tracking | MediaPipe Tasks VIDEO mode gives CPU hand landmarks with temporal tracking. OpenCV supplies the oriented frame before any UI is drawn. The camera, lighting and viewpoint still affect landmark quality. |
| Geometric L recognition | Thumb and index distances, joint angles and direction are checked relative to hand scale. Remaining fingers also matter. The method is explainable but unusual angles or occlusion can lose the gesture. |
| Virtual frame corners | Intersect the projected thumb and index axes from their MCP joints. Bound the intersection by palm scale and fall back to a midpoint if necessary. Then require two inward, opposing corners. |
| Jitter versus responsiveness | Smooth each corner with a speed- and time-dependent update. Slow motion gets greater damping and faster motion gets greater responsiveness. This preserves the precise raw signal for stability validation. |
| Brief pose errors | Strict entry thresholds prevent accidental activation. Short maintenance hysteresis tolerates a small bend only for an established pair with bounded drift. A strict observation is required to finish a capture. |
| Deliberate capture | Check raw and smoothed movement against a fixed reference and enforce monotonic freshness during a 1.5-second hold. A separate release gate prevents repeated captures from one continuous pose. |
| Composition families | Compare clipped raw and displayed proportions. Require agreement on square or portrait and a usable local pool for that family. Unsupported ratios can still display the live framing outline. |
| Offline ranking | Compare log aspect ratios and factor in quality and recent history. Weighted selection diversifies close matches. With an empty family the previous capture can persist. |
| Proportional fit | Fit within the captured rectangle on a neutral canvas. A mismatched image may show margins. Containment preserves the full source composition. |
| Memory | A lazy decoded-image LRU enforces both item and byte limits. Prepared images are separate from decoded sources. The design avoids pre-decoding the library, at the cost of higher cold-capture latency. |
| Capture and replacement | The event freezes geometry and carries a unique capture ID. Prepare and validate before preview submission. Commit the new lock and recent-history ticket only once the candidate is accepted. A failed candidate leaves the previous lock. |
| Rendering | Draw into clipped image ROIs. Blend an outgoing and incoming artwork over 200 ms by elapsed time, retaining at most one outgoing prepared buffer. At the endpoint the normal static ROI copy provides fully opaque pixels. |
| Performance measurement | Profile read, inference, gesture work, preparation, rendering and submission separately. Compare synthetic stages with physical preview measurements only where workloads align. Software timing excludes monitor refresh and device-side buffering. |

The implementation is deliberately single-threaded. It has no growing frame queue and needs no coordination between capture and animation threads. Synchronous cold image decode can still add a short pause on the capture frame. The main loop and performance reports make this cost visible.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the pipeline and state diagrams and [PERFORMANCE_REPORT.md](validation/PERFORMANCE_REPORT.md) for measured results.
