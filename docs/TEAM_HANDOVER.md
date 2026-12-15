# Team handover: read this first

The full pipeline is built and runs end to end. Your job for the rest of the week:
**understand your module, tune it on real footage, make the demo look great, and be able
to explain it.** Each module can be changed without touching the others, as long as the
JSON in `SCENE_PROTOCOL.md` stays the same.

## Ownership (swap if you prefer)

| Owner | Module | Files | Owns in the viva |
|---|---|---|---|
| **Member A (you)** | Reasoning + integration | `reasoning/risk.py`, `pipeline.py`, `server.py`, `config.py` | TTC, risk scoring, system architecture, report |
| **Shashank** | Perception | `perception/detector.py`, `geometry.py`, `kalman.py`, `lanes.py`, `videos/presets.json` | YOLO, tracking, monocular distance maths, Kalman filter, lanes + vanishing-point calibration |
| **Aneesh** | Graphics / visual simulation | `frontend/src/*` (incl. `cameraProjection.js`, `environment.js`) | Three.js scene graph, risk-field + projection shaders, weather simulation, interpolation, cameras |

Weather-aware risk (`WEATHER_FACTORS` in `config.py`, `scaled()` in `risk.py`) belongs to Member A.

Aneesh can work entirely in **Simulation** mode. It needs only the server, no video, and no
waiting for YOLO.

## 5-day plan

**Day 1: everyone runs it.** Follow the README (4 real clips are already in `videos/`).
Each person reads their own files top to bottom (they're commented for this).

**Day 2: tune on real footage.**
- Shashank: for each clip, set `horizon_ratio` (the cyan line on the camera feed should sit
  where the road meets the sky), `hfov_deg` (most phones/dashcams are 60–80°) and `height_m`.
  Sanity check: a car one lane ahead with ~4 dashed lane marks between you is ~20–30 m away.
- Member A: tune thresholds in `RiskConfig` so alerts feel right (not flickering, not silent).
- Aneesh: polish visuals (colours, model shapes, camera angles, transitions).

**Day 3: one stretch feature each (optional, pick what's realistic):**
- Shashank: **alert hysteresis** (smooth the danger level over ~0.5 s so it doesn't flicker), or
  per-video camera presets saved as JSON.
- Member A: **record & replay**: save the scene JSON stream to a file and play it back
  offline (a "black box" recorder; also a safety net if the laptop is slow during the demo).
- Aneesh: **audio warning chime** on danger (Web Audio API), or a side-by-side screen-recording
  layout for LinkedIn.

**Day 4: demo + report.** Record a 60–90 s screen capture: chase view → top view → click an alert
→ toggle the risk field. Write the report using README "How it works" + "Limitations".

**Day 5: rehearse the viva** with the questions below.

## 3-minute professor demo script

1. `udacity_project_video.mp4`, chase view: "one camera → detected, tracked, placed in metres; lanes back-projected in 3D."
2. Point at the Pipeline card: "horizon **self-calibrated** from the lane vanishing point; estimated lane width ≈ 3.7 m, which validates the geometry."
3. Tick **Road projection**, press `2`: "projective texture mapping: the live frame is projected onto the road in a shader; the real paint lines up with our 3D lanes."
4. Switch to **Simulation**, press `R` (risk field; it's off by default for the clean view), wait for a cut-in: the risk field turns red, then click the alert: "explainable: distance, closing speed, TTC."
5. Weather → **Rain**: "same scene, earlier warnings: the risk model is weather-aware; the rain is a GPU particle system."
6. Press `3`, orbit around: "it's a full 3D digital twin, not a 2D overlay."
7. **India segment** (the professor will like this most):
   - `india_delhi_stray_cattle.webm`: "COCO-trained AI, adapted to India: cows become *cattle*, an unpredictable road user, so its risk field is wider."
   - Source → **Simulation: Indian street**: "no lane markings, so we plan a *virtual lane* through traffic; the Road Chaos Index quantifies unstructured traffic; rider fusion counts people per scooter and logs **triple riding**."
   - `india_bengal_bazaar.webm`: "real bazaar road: pedestrians on the carriageway, narrow-gap warning."
   - `india_kalimpong_ghat_fog.webm` + Weather → Fog: "real ghat-road fog, and our fog mode makes warnings 1.7× earlier."
   - `india_hyderabad_two_wheelers.webm`: "autos aren't in COCO, so YOLO calls them a weak 'truck' or a 'motorcycle'; CLIP verifies each track zero-shot and they become yellow autos. People inside an auto are passengers, not pedestrians."
   - `india_delhi_stray_cattle.webm` again, watch the speedometer: "0 km/h while we wait at the junction, measured from the video itself by ground-plane visual odometry; the 3D world stands still until the car actually moves."

## Viva questions you should be able to answer

1. **Why not just use the 2D boxes?** Boxes don't tell you distance or speed; risk needs metres and m/s.
2. **How do you get depth from one camera?** Ground-plane geometry (`Z = f·h/dy`) plus known object size (`Z = f·H/h_px`), fused by reliability. Show `geometry.py`.
3. **What is the focal length in pixels?** `f = (W/2) / tan(HFOV/2)`, the pinhole camera model.
4. **Why a Kalman filter?** Raw monocular positions jitter; the filter smooths them and estimates velocity, which we can't measure directly. Noise grows with distance², so the filter trusts far measurements less.
5. **What is TTC?** Distance divided by closing speed: the time until impact if nothing changes.
6. **How is the risk field rendered?** A fragment shader evaluates, per pixel, a Gaussian for every object (up to 32), stretched along its velocity and shifted toward its future position; the result goes through a colour ramp with transparency. It's parallel on the GPU, so it costs almost nothing.
7. **Why does the 3D view look smooth when detection is ~10 fps?** The render loop runs at 60 fps and interpolates toward the latest position with `k = 1 − e^(−8·dt)` (frame-rate independent).
8. **Why video time instead of wall-clock time?** Processing may be slower than real time; velocities must be computed from the time between frames *in the video*.
9. **Biggest limitations?** Flat-road assumption, relative velocities only, approximate intrinsics, constant-velocity prediction.
10. **How is it "intelligent scene understanding" and "visual simulation"?** Understanding: detect → localise → track → predict → reason about risk. Simulation: a live 3D digital twin + GPU risk field generated from that understanding.
11. **What is a vanishing point and why does it calibrate the camera?** Parallel 3D lines (the two lane edges) project to image lines that meet at one point. For lines parallel to the road, that point lies on the horizon. So its row gives `v_h`, the most sensitive parameter in `Z = f·h/(v − v_h)`.
12. **How does the road projection work?** It's projective texture mapping, the inverse of rendering: for every road pixel the shader computes its camera-image coordinates with the pinhole model and samples the video there. From above, this is inverse perspective mapping (bird's-eye view). Why do cars look smeared? Because the mapping assumes everything lies on the road plane.
13. **How do you know your distances are right?** Two checks are on screen: the estimated lane width (~3.4–4.0 m vs. the real 3.7 m) and, in bird's-eye view, the projected lane paint is parallel and lines up with our 3D lanes. Wrong calibration would make them splay.
14. **Why does weather change the risk?** Stopping distance grows on wet roads and reaction time grows with low visibility, so thresholds scale (rain ×1.5, fog ×1.7). Same scene, earlier warning: switch weather during the demo and watch a "safe" car become "caution".
15. **Why is lane detection classical rather than deep learning?** It runs in ~7 ms on a CPU, needs no training data, and every step is explainable. Its limitation (needs painted lanes) is visible on the city clip, and a learned lane model is the obvious future work.
16. **What is India-specific about the project?** Western ADAS assumes lane discipline, marked lanes and only vehicles. We handle stray cattle (unpredictable motion model), triple riding (rider fusion), auto-rickshaws (colour/shape cue), unmarked roads (virtual lane) and measure chaos (Road Chaos Index), all without retraining the detector.
17. **How does rider fusion work?** A person is assigned to a two-wheeler if ≥35% of the person's box lies inside the bike box, their centre is over the bike and their feet are level with it. One entity per bike, with a rider count; 3+ = triple-riding violation.
18. **How is the Road Chaos Index computed?** 100 × (0.35·density + 0.25·diversity + 0.2·weaving + 0.2·vulnerable share). Diversity is the Shannon entropy of the class mix normalised by log 5; weaving is mean |lateral velocity| (a lane-discipline proxy). It reads 0 on the empty ghat road and ~63 in the Hyderabad two-wheeler swarm.
19. **How is the virtual lane planned?** Every 2.5 m ahead, try lateral positions −3…+3 m; score = clearance to nearby obstacles − swerve penalty; pick the best and smooth it. The smallest free width along the path is the "narrow gap" (a car needs ~1.9 m).
20. **Why not train a model for autos and cattle?** No time or GPU for a week-long project; a colour/shape cue plus reusing COCO's animal classes gave a working system. Fine-tuning on IDD (India Driving Dataset) is the stated future work.

## If something breaks

- `ModuleNotFoundError`: you're not using the venv; run with `.venv\Scripts\python`.
- Page loads but stays blank: check the browser console (F12). Three.js loads from a CDN, so you need internet.
- Very slow on a video: set `imgsz = 480` in `DetectorConfig`, or lower the video resolution.
- Distances clearly wrong: fix `horizon_ratio` first; it matters most.
