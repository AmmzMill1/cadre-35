# CADRE / 35 validation

The owner approved the physical interaction and visual experience. Version 1.0.0 is feature-frozen. The first GitHub-hosted Windows CI run passed on the public repository. Release tagging and publication are separate steps.

| Check | Evidence |
|---|---|
| Regression baseline | 400 tests and 16 subtests passed with generated fixtures and simulated camera activity |
| Environment | Dependency checks, configuration startup check, and CPU model verification passed using the known dependency set |
| Physical | 159.85 seconds, 15 presentations, zero failures. Ten-minute physical endurance and physical eviction remain unverified. |
| Synthetic | 36,000 frames across two endurance exercises, 380 presentations, zero failures, and cache eviction exercised |
| Historical local setup | Isolated source tests used staged dependencies and the verified model. Live downloads could not be verified during that restricted local run. |
| Continuous integration | The first GitHub-hosted Windows Server 2022 and CPython 3.12.5 x64 run passed. The earlier isolated export also passed its tests, dependency check, and startup check with staged dependencies and without model files or personal artwork. |
| Privacy | Public source excludes credentials, private artwork and indexes, provider assets, model binaries, camera footage, and profiling logs. |

## First GitHub-hosted Windows run

Verified on commit `7c6e6dad941b3afaec61c177ed91af239b8cc2a7`. The total job duration was **1 minute 42 seconds**.

| Step | Result |
|---|---|
| Locked dependency installation | Passed |
| Generated test fixtures | Passed |
| Pytest | 400 tests and 16 subtests passed, zero failures, 11.46 seconds |
| Dependency and startup checks | Passed |

The hosted job verifies dependency installation and automated checks. Model acquisition and physical webcam endurance remain separate.

See the [physical and synthetic measurements](PERFORMANCE_REPORT.md) and [local publication report](../maintainers/PUBLICATION_REPORT.md).
