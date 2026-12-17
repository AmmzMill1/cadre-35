# CADRE / 35 portfolio

## GitHub description

Offline Windows computer vision application that turns two-handed framing gestures into fixed artwork compositions using MediaPipe and OpenCV.

## Résumé

- Conceived and directed an AI-assisted Windows computer vision project that tracks two hands and recognizes opposing L-shaped gestures in real time using MediaPipe and OpenCV.
- Defined and validated geometric corner estimation, adaptive smoothing, gesture hysteresis and a 1.5-second capture state machine with immutable placement and release gating.
- Validated 29.97 preview FPS at 1280 × 720 in a 105.44-second physical session with ten successful presentations. Directed offline artwork rendering, bounded caching and a time-based dissolve.

## LinkedIn project description

CADRE / 35 is an experiment in gesture and composition. Two opposing L gestures form a live rectangle. Holding it steady reveals a locally supplied album cover or poster, which stays fixed as the hands move away. I conceived the product, set the interaction and visual direction, specified and iterated on requirements with AI-assisted implementation, and tested the application on my physical camera. The app runs on Windows with OpenCV, MediaPipe Tasks and local artwork. My measured 1280 × 720 session delivered 29.97 preview FPS and ten successful presentations with zero failures. I later approved the fullscreen, clean presentation and reveal treatment after physical use.

## Case study

**Motivation.** Make framing itself the interaction. The viewer uses their hands to choose a space within the live image.

**Problem.** A raw landmark stream jitters. A regular two-hand pose might look similar to the gesture for a few frames, and a fixed image must stay independent of later hand movement.

**Design.** Frame, hold, and reveal. An emerald rectangle communicates intent. A thin bottom edge shows the minimum hold, and a short dissolve leaves the artwork as the focal point.

**Approach.** A CPU hand model feeds explicit geometry and a timed state machine. Speed-adaptive smoothing helps the outline, while a fixed reference checks movement in both raw and smoothed geometry. On a successful hold, selection and fitting run locally and the preview commits immutable placement.

**Verification.** The physical reference session recorded 29.97 preview FPS, 29.98 tracking FPS, ten presentations and zero failures. The subsequent visual approval was qualitative. Automated tests and synthetic endurance separate repeatable engineering checks from on-device feel.

**Lessons.** A smooth drawing is not evidence of a stable gesture. Profiling individual stages reveals which costs dominate. The best visual pass kept the capture rules unchanged and separated the interface from camera input.

## Interview preparation

| Question | Answer |
|---|---|
| Why use MediaPipe? | It supplies CPU hand landmarks and VIDEO tracking through a local model. CADRE / 35 supplies the gesture rules and interaction itself. |
| How do landmarks become coordinates? | Convert normalized points to oriented preview pixels. Use the frame's dimensions and consistent timestamps before doing gesture geometry. |
| How is an L detected? | Check joint angles, relative digit reach, thumb/index perpendicularity and whether the other digits are extended. |
| How is the rectangle computed? | Intersect projected digit axes to estimate corners, choose the diagonal arrangement and require both Ls to point inward. |
| How do you reduce jitter? | Use an adaptive corner filter driven by speed and elapsed time. Stronger smoothing for slower motion helps the outline stay steady. |
| Why use hysteresis? | A small bend should not erase an established pose. Strict entry and final confirmation preserve intentional activation. |
| How are accidental captures prevented? | Require fresh temporal samples, a consistent composition family and stable raw and smoothed geometry for 1.5 seconds, followed by release before rearming. |
| Why compare against a fixed reference? | Frame-to-frame movement can be small during continuous drift. A fixed reference exposes accumulated displacement. |
| How do aspect ratios govern selection? | Inclusive square and portrait bands route to album and movie/TV pools. Unsupported ratios interrupt hold. |
| How is a specific image chosen? | Rank within the family by logarithmic aspect distance, avoid the previous artwork when possible and draw from close candidates with quality and recency preferences. |
| How does the cache stay bounded? | LRU eviction checks both image count and total decoded bytes. The limits are 24 images and 128 MiB. |
| How is aspect ratio preserved? | Contain-fit the source into the captured bounds. Fill spare space with a neutral matte. |
| What happens when a replacement fails? | The old immutable lock stays accepted. Recent history updates only after a candidate is successfully submitted. |
| How does the dissolve stay efficient? | Blend clipped ROIs into the current preview using elapsed monotonic time. After 200 ms, switch to a fully opaque static copy. |
| What makes runtime offline? | The model, index and image files are on disk. Fetching dependencies or the model is an explicit setup operation. |
| What does 29.97 FPS measure? | Native preview submissions during a physical session. It gives no direct information about display refresh or sensor-to-display latency. |
| What are the current limits? | Hand visibility and lighting matter, portrait and square are the supported reveal families, and a cold image decode can delay a capture frame. |
| What would you investigate next? | Compare camera backends physically, quantify cold-capture outliers and reassess the need for asynchronous preparation only if measurements justify it. |
