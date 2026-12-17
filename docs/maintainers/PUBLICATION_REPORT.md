# CADRE / 35 publication checklist

Version 1.0.0 is feature-frozen. Repository creation, visibility changes, pushing, tagging for release, and publication require separate authorization.

## Recommended GitHub settings

| Field | Recommendation |
|---|---|
| Repository name | `cadre-35` |
| Description | Native Windows computer vision app that turns two-handed framing gestures into offline artwork reveals. |
| Topics | `computer-vision`, `hand-tracking`, `gesture-recognition`, `creative-coding`, `mediapipe`, `opencv`, `python` |
| Default branch | `main` |
| Social preview | [1280 × 640 PNG](../assets/brand/social-preview.png) |
| Issues | Enable for reproducible bugs and installation reports |
| Discussions | Keep off for the initial release |
| Release tag and title | `v1.0.0` and **CADRE / 35 v1.0.0** |
| Release notes | [Version 1.0.0](../releases/RELEASE_NOTES.md) |
| Visibility | Public after approval |

## Source archive

After authorization, tag the reviewed commit and use its GitHub-generated source ZIP and tarball. If a standalone archive is needed, generate it from the same commit or tag with `git archive`, never by compressing a workstation folder. Inspect the resulting paths and record a SHA-256 for any separately distributed archive. The source package contains the code, docs, and original visuals. Users acquire dependencies and the Hand Landmarker model during setup and import their own artwork.

## Repository organization

| Before | Curated layout |
|---|---|
| Architecture and engineering summary at root | [Engineering docs](../README.md) |
| Artwork, gesture, and visual specifications at root | `docs/specifications/` |
| Performance and validation reports at root | `docs/validation/` |
| Release notes at root | `docs/releases/` |
| Publication, portfolio, and demonstration planning at root | `docs/maintainers/` |
| Visuals in `docs/assets/` | Same location and approved binary and SVG assets |

The root retains orientation, licensing, contributing, change history, dependency manifests, entry points, and the catalog fixture. The application, tests, tools, dependencies, license, and visual assets retain their original contents.

## Readiness

- [x] Visual identity approved. Hero, social preview, wordmarks, and interaction illustration retained.
- [x] MIT license and the approved GitHub noreply identity retained.
- [x] Local regression suite, dependency integrity, startup check, documentation links, and repository privacy reviewed. See [validation](../validation/FINAL_VALIDATION_REPORT.md).
- [x] Minimal [Windows CI](../../.github/workflows/windows.yml) configured.
- [ ] Verify a fresh network-backed installation and the first hosted CI run after authorization.
- [ ] Review the curated README and final tree.
- [ ] Approve footage and distribution rights before adding a demonstration.
- [ ] Authorize repository creation, pushing, and release publication separately.
