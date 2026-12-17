<img src="docs/assets/brand/hero.png" alt="CADRE / 35. An experiment in gesture and composition. Frame. Hold. Reveal." width="1600">

# CADRE / 35

**Frame. Hold. Reveal.**

A native Windows computer vision application that turns two-handed framing gestures into interactive visual compositions. Form a rectangle with your hands, hold it still, and reveal an album cover or poster that stays where you framed it. Camera processing and artwork selection run locally after setup.

[Interaction](#01--interaction) · [Engineering](#02--engineering) · [Install](#03--installation) · [Controls](#05--controls-and-configuration)

<!-- Place an authentic demonstration here after the footage is approved. -->

**29.82 FPS** at 1280 × 720 in a physical camera session, with **15 reveals** and zero presentation failures.

## 01 / Interaction

<img src="docs/assets/interaction/frame-hold-reveal.svg" alt="Diagram of opposing L poses creating a rectangle, the bottom edge filling during a hold, and artwork remaining in place." width="1440">

*Interaction illustration with original geometric artwork.*

1. **Frame.** Point two opposing L shapes inward with your thumbs and index fingers. An emerald outline follows the virtual corners.
2. **Hold.** Keep a supported composition steady for **1.5 seconds**. Progress fills the lower edge.
3. **Reveal.** An image dissolves into the captured rectangle over **200 ms**. Release your hands before framing again. The artwork stays put.

[Visual specification](docs/specifications/VISUAL_SPEC.md)

## 02 / Engineering

MediaPipe receives the oriented camera frame before any overlays are drawn. Geometric checks pair opposing hands, adaptive smoothing stabilizes the outline, and a fixed-reference validator checks raw and smoothed motion. A capture event freezes its geometry before the local artwork manager prepares a proportionally fitted reveal. A failed replacement preserves the prior artwork.

```mermaid
flowchart LR
    Camera["Local camera"] --> Track["MediaPipe landmarks"]
    Track --> Frame["Opposing Ls, geometry, smoothing"]
    Frame --> Capture["Stability and immutable capture"]
    Capture --> Preview["Artwork dissolve and native preview"]
```

| Evidence | Result |
|---|---|
| Physical camera, 159.85 s | 29.82 FPS display and tracking, 20.856 ms mean processing, 18.035 ms inference, 0.084 ms gesture evaluation |
| Two synthetic endurance runs | 36,000 frames, 380 successful presentations, zero presentation failures |

Cold artwork preparation averaged **36.118 ms** in the physical run. Its slowest preparation took **172.980 ms**. Capture and startup can produce occasional latency spikes. The physical run lasted about 2 minutes 40 seconds. The recorded FPS measures application throughput.

[Architecture](docs/ARCHITECTURE.md) · [Performance](docs/validation/PERFORMANCE_REPORT.md) · [Documentation](docs/README.md)

## 03 / Installation

Verified on **Windows x64 with CPython 3.12.5**. Run PowerShell from the repository root.

```powershell
python --version
python -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install --only-binary=:all: -r requirements-lock.txt
& $python -m tools.setup_assets
& $python -m tools.setup_assets --check
```

Initial dependency installation and model acquisition require internet access unless you supply local dependencies and the model. The check verifies the local Hand Landmarker bundle with CPU VIDEO inference and prints its SHA-256. See [asset attribution](THIRD_PARTY_NOTICES.md) for the reference digest and model documentation.

Launch with `& $python main.py`. Normal operation works offline. An empty library still supports live framing and preview.

## 04 / Bring your artwork

| Frame | Width ÷ height | Library category |
|---|---:|---|
| Square | 0.85–1.15 inclusive | Album covers |
| Portrait | 0.55–0.80 inclusive | Movie and television posters |

Create the relevant input folders or pass paths to existing folders or files. Imports accept JPEG, PNG, and WebP, preserve filenames and originals, check exact duplicates by hash, and prepare separate copies for the local library. A supported family with no usable artwork cannot reveal.

```powershell
New-Item -ItemType Directory -Force -Path .\manual_artwork\albums, .\manual_artwork\movies, .\manual_artwork\television | Out-Null
# Add your images, then run the matching import commands.
& $python -m tools.import_personal_artwork --category albums .\manual_artwork\albums
& $python -m tools.import_personal_artwork --category movies .\manual_artwork\movies
& $python -m tools.import_personal_artwork --category television .\manual_artwork\television
& $python main.py
```

Personal artwork and indexes are excluded from the source package. Keep `manual_artwork/` private and use imagery you have permission to display in public demonstrations.

## 05 / Controls and configuration

| Key | Action |
|---|---|
| **R** | Reset artwork and framing |
| **D** | Toggle diagnostics in normal mode |
| **F** | Toggle native fullscreen |
| **H** | Toggle clean presentation |
| **Q** / **Esc** | Quit |

The default requests camera 0 at 1280 × 720 and 30 FPS. The camera negotiates the actual mode. Use `--camera-index`, `--backend` (`auto`, `msmf`, or `dshow`), `--width`, `--height`, `--fps`, or `--flip`. Add `--profile` for shutdown timings.

## 06 / Verification and limits

```powershell
& $python -m tools.setup_assets --placeholders-only
& $python -m pytest -q
& $python -m pip check
& $python main.py --check
```

The local baseline is **400 tests and 16 subtests**. Tests use generated fixtures and simulated camera activity. The [Windows workflow](.github/workflows/windows.yml) is configured for the same checks. Hosted CI has yet to run.

Both hands need to be visible. Poor lighting, motion blur, and occlusion can interrupt a hold. Captures support square and portrait compositions. Physical endurance over ten minutes and physical cache eviction remain unverified.

## 07 / License and attribution

Original project materials are available under the [MIT license](LICENSE). Dependencies, the separately obtained MediaPipe model, and user-supplied artwork have their own terms. [Third-party notices](THIRD_PARTY_NOTICES.md) · [Release notes](docs/releases/RELEASE_NOTES.md)
