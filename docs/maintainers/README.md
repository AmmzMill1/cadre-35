# Maintainer notes

| Topic | Guide |
|---|---|
| Publication | [Repository metadata, source archive and release checklist](PUBLICATION_REPORT.md) |
| Demonstration | [Shot list, capture plan and asset guidance](DEMO_GUIDE.md) |
| Portfolio | [Project summary and talking points](PORTFOLIO.md) |

## Artwork tools

`tools/setup_assets.py` handles model setup and generated fixtures. `tools/import_personal_artwork.py` is the supported personal-artwork importer. `tools/preview_artwork.py` and the benchmark tools support local diagnostics.

The provider-era commands in `tools/download_artwork.py`, `tools/expand_artwork.py`, `tools/review_expansion.py`, and `tools/cov_album_search.py` remain in place for regression coverage and historical reproducibility. Several share code with the current application and the installer. Model setup imports its model URL from `tools/artwork_sources.py`. The personal importer uses the manifest lock, and runtime inventory uses the shared catalog and image helpers. Provider and album tests cover acquisition, HTTP, review, manual imports, and validation. The root catalog is a metadata test fixture. Removing or relocating this tooling would require a separate dependency review and test migration.

## Continuous integration

The [Windows workflow](../../.github/workflows/windows.yml) uses CPython 3.12.5 x64 and creates the repository-local virtual environment expected by the test suite. It installs the lockfile, generates fixtures, runs pytest, checks installed dependencies, and invokes the startup check. The workflow has read-only repository access and disables checkout credential persistence. It uses public package downloads and generated fixtures. The model download and physical webcam runs are separate from CI.

The offline portion of the workflow passed in an isolated export seeded with the existing locked dependencies. The export used generated fixtures and contained no model or personal artwork. A fresh locked dependency download could not complete in the restricted environment. Hosted execution remains unverified.
