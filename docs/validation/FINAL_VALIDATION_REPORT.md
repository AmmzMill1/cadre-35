# CADRE / 35 validation

The owner approved the physical interaction and visual experience. Version 1.0.0 is feature-frozen. The public checkout has been prepared locally and awaits publication approval.

| Check | Evidence |
|---|---|
| Regression baseline | 400 tests and 16 subtests passed with generated fixtures and simulated camera activity |
| Environment | Dependency checks, configuration startup check, and CPU model verification passed using the known dependency set |
| Physical | 159.85 seconds, 15 presentations, zero failures. Ten-minute physical endurance and physical eviction remain unverified. |
| Synthetic | 36,000 frames across two endurance exercises, 380 presentations, zero failures, and cache eviction exercised |
| Clean install | Isolated source tests used staged dependencies and the verified model. Live downloads could not be verified in the restricted environment. |
| Continuous integration | Windows Server 2022 and CPython 3.12.5 x64 workflow prepared. An isolated export with staged dependencies passed the 400 tests, 16 subtests, dependency check, and startup check without model files or personal artwork. GitHub-hosted execution remains unverified. |
| Privacy | Public source excludes credentials, private artwork and indexes, provider assets, model binaries, camera footage, and profiling logs. |

See the [physical and synthetic measurements](PERFORMANCE_REPORT.md) and [local publication report](../maintainers/PUBLICATION_REPORT.md).
