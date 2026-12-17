# CADRE / 35 v1.0.0

An experiment in gesture and composition.

Two opposing L poses create a live frame. A 1.5-second hold reveals locally supplied artwork through a 200 ms dissolve. Lowering your hands leaves the artwork locked. Windows x64, CPython 3.12.5, and offline operation after setup are documented in the [README](../../README.md).

Square frames reveal album artwork. Portrait frames reveal movie or television artwork. Fullscreen and clean presentation are available from the keyboard. The source distribution excludes all personal artwork and model binaries.

The owner approved the physical interaction. The recorded 159.85-second physical profile averaged 29.82 display FPS at 1280 × 720 and completed 15 presentations with zero failures. [Performance and limitations](../validation/PERFORMANCE_REPORT.md)

The first GitHub-hosted Windows CI run passed on `7c6e6dad941b3afaec61c177ed91af239b8cc2a7`. Locked dependency installation, fixture generation, and dependency and startup checks passed. Pytest completed **400 tests and 16 subtests with zero failures in 11.46 seconds**. The job took **1 minute 42 seconds**.

The source is [MIT licensed](../../LICENSE). Install the public dependencies and acquire the model separately using the README instructions. See the [validation report](../validation/FINAL_VALIDATION_REPORT.md) for local and hosted checks and remaining limits.
