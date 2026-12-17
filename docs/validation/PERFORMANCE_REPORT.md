# CADRE / 35 performance

## Physical profile

The latest user-run physical profile lasted **159.85 seconds** at **1280 × 720** with 4,614 submitted frames. The owner separately approved the interaction and visual experience.

| Measure | Result |
|---|---:|
| Average display and tracking throughput | 29.82 FPS each |
| Mean frame processing | 20.856 ms |
| Mean MediaPipe inference | 18.035 ms |
| Mean gesture evaluation / coordinate smoothing | 0.084 / 0.016 ms |
| Mean artwork preparation / compositing | 36.118 / 0.175 ms |
| Artwork presentations / failures | 15 / 0 |
| Startup to first preview | 5,768.95 ms |
| Final / maximum sampled working set | 175.8 / 243.0 MiB |
| Decoded cache at exit | 15 images, approximately 9.40 MiB |
| Diagnostic frames | 1,803 |
| Mean full loop with diagnostics on / off | 33.416 / 33.542 ms |

Cold decode and verification averaged **27.190 ms** across all 15 preparations. The slowest preparation was **172.980 ms**, and the slowest full loop took **731.370 ms** near startup. Six preview intervals reached at least twice the target frame period. Diagnostics samples came from different sections of the run and do not isolate diagnostic overhead. No physical eviction was observed.

## Synthetic measurements

Two accelerated 18,000-frame exercises recorded 200 and 180 presentations respectively, with zero failures. The second covered fullscreen, clean presentation, diagnostics, reset, and unsupported poses. They observed 161 and 141 cache evictions and ended with 24 cached images each. The cache is capped at 24 images and 128 MiB. The synthetic CPU pipeline with actual model inference on generated input averaged 12.954 ms. These are separate workloads from the physical profile.

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m tools.benchmark_presentation --frames 180
& $python -m tools.benchmark_endurance --frames 18000
& $python -m tools.benchmark_endurance --frames 18000 --exercise-controls
```

The endurance benchmark requires a populated local library. Camera and display latency vary by system. Preview submission FPS does not measure display refresh or sensor-to-screen latency. A ten-minute physical run remains unverified.
