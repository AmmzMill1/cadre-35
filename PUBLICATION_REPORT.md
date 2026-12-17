# CADRE / 35 publication report

**Local preparation.** Version 1.0.0 is feature-frozen. Remote repository creation, pushing, and release publication require separate authorization.

## Source and checks

Verified the original source archive before extraction. It contains 86 entries, weighs 257,219 bytes, and matches SHA-256 `ddf0d1091b886ca6c4ac403385e62b71bd3bfc9de7bcf445914873183d659d11`. The public checkout uses a fresh `main` branch and an approved GitHub noreply identity for author and committer.

- **400 tests and 16 subtests passed** in the public workspace. `pip check` reported no broken requirements. `main.py --check` and local CPU model verification passed.
- Live model and dependency hosts could not be resolved in the execution environment. The verification environment used the known installed dependencies and the existing verified model.
- Application modules, tests, configuration, dependencies, and setup tools match the source candidate. Publication edits cover documentation, local ignore rules, and original visual assets.
- Public source excludes personal or provider images, private indexes, credentials, model binaries, camera footage, logs, test caches, and generated setup data. The historical catalog supports regression tests. It contains no image files. The staged audit verified 102 paths and 30 internal links.

## Repository settings

| Field | Proposed value |
|---|---|
| Name | `cadre-35` |
| Description | An experiment in gesture and composition. Real-time computer vision, geometric hand tracking and offline visual rendering. |
| Topics | `computer-vision`, `hand-tracking`, `gesture-recognition`, `creative-coding`, `mediapipe`, `opencv`, `python` |
| Default branch | `main` |
| Social image | [1280 × 640 PNG](docs/assets/brand/social-preview.png) |
| Issues | Enable for reproducible bugs and installation reports |
| Discussions | Leave off for the initial release |
| Release | Tag `v1.0.0`, title “CADRE / 35 v1.0.0” |
| Visibility | Public after explicit approval |

## Public file tree

```text
cadre-35/
  main.py, config.py, VERSION
  requirements.txt, requirements-dev.txt, requirements-lock.txt
  src/                  Runtime
  tools/                Model setup, import, benchmarks, archived test utilities
  tests/                Generated fixtures and regression tests
  artwork_catalog.json  Metadata fixture
  docs/assets/
    brand/              Hero, social preview, and wordmark variants
    interaction/        Original Frame / Hold / Reveal illustration
  README.md, ARCHITECTURE.md, TECHNICAL_SUMMARY.md
  ARTWORK_SPEC.md, GESTURE_SPEC.md, VISUAL_SPEC.md
  PERFORMANCE_REPORT.md, FINAL_VALIDATION_REPORT.md
  PORTFOLIO.md, DEMO_GUIDE.md
  CHANGELOG.md, RELEASE_NOTES.md, PUBLICATION_REPORT.md
  CONTRIBUTING.md, THIRD_PARTY_NOTICES.md, LICENSE
  .gitignore, .gitattributes
```

The separate 1920 × 1080 demo assets include editable SVG and PNG exports for the opening, closing, thumbnail, and transparent technical overlay. No demonstration footage was generated. See the [demo shot list and integration plan](DEMO_GUIDE.md).

Visual QA covered original SVG and PNG exports, including the hero and interaction illustration at approximately phone width, wordmarks on light and dark backgrounds, and the transparent overlay composited against a neutral surface. The 1280 × 640 social PNG is 64,188 bytes. The README was converted to local Markdown HTML for markup inspection. Native GitHub rendering was unavailable before publication. No CI badge or remote workflow result is claimed.

## Release checklist

- [x] Confirm the copyright holder and finalize the MIT notice.
- [x] Confirm the public-facing Git author and committer identity.
- [ ] Review the rendered graphics and README.
- [ ] Verify a network-backed installation on the supported Windows and Python version.
- [ ] Record and clear rights for actual demonstration footage when it is available.
- [ ] Authorize remote creation, visibility, and publication separately.
