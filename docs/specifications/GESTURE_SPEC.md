# Gesture and capture

Two opposing thumb-and-index L poses form a rectangle. The camera frame is oriented before landmark extraction, and all subsequent coordinates use preview space. Pose checks use digit reach, joint angles, other-finger extension, and projected direction. Virtual corners are estimated from projected axes with a bounded midpoint fallback.

The hands must point into opposite corners. CADRE / 35 checks both diagonal arrangements, applies adaptive smoothing, and holds a fixed reference against which it evaluates both raw and smoothed movement. Fresh strict input establishes the hold. Bounded continuity tolerates small bends within an established gesture. A fresh strict sample must complete the capture.

Square and portrait classification uses the supported bands in [ARTWORK_SPEC.md](ARTWORK_SPEC.md). Raw and displayed families must agree. Movement or a family change resets the hold reference. Stale or ineligible frames interrupt the hold. A brief visual grace period can preserve the outline when hands disappear.

After **1.5 seconds** of stability, the event freezes the rectangle and composition. Valid release is required before another capture. Reset clears artwork and requires release if the gesture remains held. The prepared reveal uses a **200 ms** dissolve and stays fixed when hands lower. See the [state diagram](../ARCHITECTURE.md#gesture-to-capture-state) and [presentation rules](VISUAL_SPEC.md).
