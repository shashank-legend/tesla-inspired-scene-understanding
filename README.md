# Vision Dashboard: monocular 3D scene understanding with a predictive risk field

**Theme:** Intelligent Scene Understanding & Visual Simulation

A Tesla-inspired driving visualisation built from a **single ordinary dashcam video**:
no lidar, no radar, no GPU required. The system detects and tracks road users, estimates
where they are in metres, predicts where they're going, scores collision risk, and renders
everything as a live 3D digital twin with a GPU-shaded **risk field** on the road.

```
 dashcam frame ─► YOLO11 detect ─► ByteTrack IDs ─► monocular 3D ─► Kalman filter ─► risk reasoning ─► WebSocket ─► Three.js 3D twin
                  (what?)          (which one?)     (where? in m)   (how fast?)      (how dangerous?)    (JSON)       + risk-field shader
```

## What's new compared to typical projects

| Typical student project | This project |
|---|---|
| 2D boxes drawn on video | Objects placed in **metric 3D** from one camera (ground-plane + size-prior fusion) |
| Static "Tesla-like" car icons | Live 3D twin driven by real tracked positions & velocities |
| No notion of motion | **Kalman-filtered velocity**, 3-second **trajectory prediction** (ghost paths) |
| "Car detected" | **Time-to-collision**, cut-in detection, vulnerable-road-user weighting |
| Binary alert | **Predictive risk field**: an anisotropic Gaussian field evaluated per-pixel in a GLSL shader |
| Black-box warning | **Explainable alerts**: every warning says *why* ("14 m ahead · closing 3.2 m/s · TTC 4.4 s") |
| Hand-tuned camera constants | **Self-calibrating camera**: the horizon is recovered live from the lane **vanishing point** |
| Lane lines drawn in 2D | Lanes **back-projected to metres** and rendered in 3D, plus **lane-departure warning** |
| Separate "bird's-eye" image | **Projective texture mapping**: the live camera frame is projected onto the 3D road in a shader (inverse perspective mapping) |
| Weather as decoration | **Environment simulation** (night / rain / fog with headlights, tail lights, GPU rain) that also makes the **risk model weather-aware** |
| "It runs" | **Per-stage latency profiling** shown live (decode / lanes / detect / track+risk / encode) |

## Built for Indian roads

Driver-assist systems are designed for lane discipline, marked lanes and vehicles only.
Indian roads have none of the three, so this project adds an India layer (all running on
a CPU, with **no retraining**: geometry and colour reasoning on top of a COCO detector):

| Indian road problem | What the system does | Where |
|---|---|---|
| Stray cattle and dogs on the carriageway | Detects them (cow/horse/sheep/elephant confusions merged into **cattle**), treats them as **unpredictable** (can step into the path any time) and raises risk ×1.45 | `perception/india.py`, `reasoning/risk.py` |
| 2–4 people on one scooter (COCO sees 1 bike + N persons) | **Rider fusion** → one two-wheeler with a rider count; **triple-riding violation** log (Motor Vehicles Act) | `perception/india.py`, `reasoning/india.py` |
| Auto-rickshaws aren't a COCO class (YOLO calls them a weak "truck 0.29" / "car 0.18" or a "motorcycle" with riders) | Weak vehicle boxes kept as candidates and **verified zero-shot by CLIP** per track (background thread); colour + shape cue as fallback; passengers inside merged into the auto; duplicate boxes on one auto removed; own 3D model | `perception/classifier.py`, `perception/india.py`, `frontend/src/models.js` |
| Walls / shop fronts detected as "truck" | CLIP rejects vehicle tracks it sees as background | `perception/classifier.py` |
| No lane markings | **Virtual lane**: max-clearance corridor planned through traffic + **narrow-gap** warning when < 2.4 m | `reasoning/india.py` |
| Bikes filtering past within a hand's width | **Two-wheeler squeeze** alert | `reasoning/india.py` |
| "How chaotic is this road?" | **Road Chaos Index** 0–100 = density + class diversity (Shannon entropy) + lateral weaving + vulnerable share | `reasoning/india.py` |
| Testing without footage | **Indian street simulator**: left-hand traffic, autos, weaving bikes, cows, pedestrians on road, oncoming traffic on the right | `pipeline.py` (`IndiaSimSource`) |
| Your own car's pillar/bonnet detected as "car" | Ego-occluder filter | `perception/india.py` |
| Waiting at a signal looked like driving; proximity alarms in a stationary queue | **Ego-motion from the video** (photometric ground-plane odometry): the 3D world only moves when we move; no proximity alarm while we are stopped and nothing approaches | `perception/egomotion.py`, `reasoning/risk.py` |

Five CC-licensed Indian clips are included (Bengal bazaar, Bengal highway, Delhi stray
cattle, Hyderabad two-wheelers, Kalimpong ghat road in fog).

## Run it (Windows)

```powershell
cd backend
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
```

**macOS / Linux:** `./start.sh` (creates the venv, installs everything, opens the browser).
**Windows:** double-click `start.bat`. Open **http://localhost:8000**. Four real dashcam clips are
included in `videos/` (credits in `videos/README.md`); choose one from the dropdown, or choose
**Simulation** (works without any video).

The first run downloads `yolo11n.pt` (~6 MB) automatically.

Dashboard cluster: gear (P/D), turn indicators from measured yaw, an Autosteer-style lane status (blue = real lanes locked, purple = virtual lane, amber = drifting), an edge glow that turns amber/red with the threat level, and a coloured aura under our car.

Controls: `Space` play/pause · `1` chase view · `2` top view · `3` orbit (drag to rotate) ·
`P` road projection · `R` risk field · `L` labels · weather dropdown (day/night/rain/fog) · click a car or an alert to
inspect it · `Esc` deselect.

**Best demo:** `udacity_project_video.mp4` → tick *Road projection* → press `2` (top view).
You see a live bird's-eye view where the real painted lanes line up with the detected 3D lanes.

## Testing and benchmark

```bash
make test     # 37 unit tests: geometry, Kalman, risk model, simulator, server (no GPU/video)
make bench    # offline accuracy benchmark -> docs/benchmark.json
```

`backend/evaluate.py` renders objects at known positions through a virtual pinhole camera
(with pixel noise) and measures how well the real geometry, Kalman and risk code recover them,
independently of the YOLO detector. Headline results (see `docs/benchmark.json`):

| Experiment | Result |
|---|---|
| Fused distance vs. best single cue | 15-22 % lower error than the better of the two single cues at every range |
| Outlier-gated Kalman (6 % bad measurements) | velocity error 1.10 -> 0.57 m/s, TTC error 0.61 -> 0.22 s |
| Wrong horizon by 20 px | distance error 2.3 % -> 10.5 %, the reason for lane-based self-calibration |
| Braking-demand alerts | `danger` is raised when the required deceleration exceeds 6 m/s² (4 m/s² in rain, 3.5 m/s² in fog) |

CI (`.github/workflows/ci.yml`) runs the tests on Python 3.9 and 3.11 for every push.
`GET /api/health` and `GET /api/config` expose liveness and the live tunable numbers.

## Binocular (stereo) mode

The monocular pipeline can also run on a **rectified side-by-side stereo pair** (left | right), which adds a
direct depth measurement `Z = f·B/d` (`perception/stereo.py`, OpenCV SGBM, CPU). Stereo and the monocular
cues are fused by inverse-variance weighting (stereo error grows as `Z²/(f·B)`, so it dominates up close
and with a long baseline).

```bash
# 1. get a KITTI raw drive (registration needed: cvlibs.net/datasets/kitti), convert it to a side-by-side video
python backend/kitti_to_sbs.py <drive_dir> videos/kitti_0001_sbs.mp4
# 2. paste the printed line into videos/presets.json ("stereo_baseline_m": 0.54), restart, pick the video
# 3. real-data accuracy on KITTI Stereo 2015 against lidar ground truth
python backend/evaluate_stereo.py --kitti <KITTI_stereo_2015>/training
# synthetic benchmark (no data needed)
python backend/evaluate_stereo.py
```

Synthetic result (car, 40 m / 60 m range, mean abs. error): baseline 0.54 m monocular 5.9 % / 7.0 % vs stereo
**2.1 % / 1.8 %**; baseline 0.12 m (ZED-like) stereo is *worse* than monocular at that range (18.6 % / 8.7 %) at every range tested,
showing why baseline matters. Other stereo sources: ZED 2 / OAK-D (side-by-side recording).

## Learned depth and datasets (optional)

`DEPTH=1 ./start.sh` adds a neural metric-depth cue (Depth Anything V2, free weights, needs `pip install transformers pillow` and a GPU:
Apple MPS or CUDA). It is **off by default**: it slowed the detector 3-7x on a MacBook and is not yet validated against ground truth.
See `docs/DATASETS_AND_TRAINING.md` for what is measured, the free datasets (BDD100K, IDD, KITTI, DrivingStereo, CULane...) and
how to fine-tune YOLO on Indian roads. `backend/compare_depth.py` and `backend/evaluate_neural_depth.py` check the neural depth.

## Project structure

```
backend/app/
  config.py               all tunable numbers (camera, thresholds)
  perception/detector.py  [Perception] YOLO11n + ByteTrack
  perception/geometry.py  [Perception] pixels -> metres (monocular distance, optional stereo fusion)
  perception/depth.py     [Perception] optional neural metric depth (Depth Anything V2)
  perception/stereo.py    [Perception] binocular disparity -> depth (SGBM), side-by-side input
  perception/kalman.py    [Perception] smoothing + velocity estimation
  perception/lanes.py     [Perception] lanes, vanishing-point self-calibration, departure
  perception/india.py     [Perception] rider fusion, auto-rickshaws, passengers, cattle, ego-occluders
  perception/classifier.py [Perception] CLIP zero-shot verification (autos, false positives)
  perception/egomotion.py [Perception] our own speed + yaw rate from the road surface
  perception/orientation.py [Perception] stable heading of every road user
  reasoning/india.py      [Reasoning]  chaos index, virtual lane, squeeze, violations
  reasoning/risk.py       [Reasoning]  trajectory prediction, TTC, risk, explanations
  pipeline.py             [Reasoning]  glues the stages; VideoSource + SimSource
  server.py               [Reasoning]  FastAPI + WebSocket streaming
frontend/
  index.html, style.css   dashboard layout
  src/world.js            [Graphics]   Three.js scene, ego car, entities, cameras
  src/riskField.js        [Graphics]   GLSL risk-field shader
  src/models.js           [Graphics]   procedural low-poly vehicles / pedestrians
  src/cameraProjection.js [Graphics]   projective texture mapping (camera -> road, IPM)
  src/environment.js      [Graphics]   day/night/rain/fog, headlights, rain particles
  src/hud.js              [Graphics]   alerts, inspector, risk timeline
  src/main.js             [Graphics]   WebSocket + UI wiring
docs/SCENE_PROTOCOL.md    the JSON contract between backend and frontend
docs/TEAM_HANDOVER.md     who owns what, day plan, viva prep
```

## How it works (short)

1. **Detection & tracking:** YOLO11-nano finds cars, trucks, buses, people, bikes and lights.
   ByteTrack links boxes across frames so each object keeps an ID.
2. **Monocular distance:** two cues are fused:
   - *Ground plane:* a pinhole camera at height *h* sees a road point *dy* px below the horizon at distance `Z = f·h / dy`.
   - *Size prior:* a car ~1.5 m tall that appears *H* px tall is at `Z = f·1.5 / H`.
   The cues are weighted by reliability (ground cue degrades near the horizon and when the box is cut off by the image edge), and their disagreement becomes a confidence score. Lateral offset: `X = (u − cx)·Z / f`.
3. **Kalman filter:** a constant-velocity filter on `[x, z, vx, vz]` per track, with Mahalanobis **outlier gating** (a measurement beyond the 99 % chi-square gate is down-weighted unless it persists for 3 frames). Measurement noise grows with `z²` (monocular depth error grows quadratically with distance), so far-away jitter is trusted less.
4. **Risk reasoning:** predicts 3 s of motion; computes TTC = `z / closing speed` and the **braking demand** `a = v² / (2(z − 2 m))` (the deceleration needed to stop in time; > 3 m/s² = caution, > 6 m/s² = danger, limits shrink in rain/fog); checks whether the path enters the ego corridor (cut-ins); combines TTC, proximity and in-path terms (×1.25 for pedestrians/cyclists) into a 0–1 risk and a safe/caution/danger level with a text reason.
5. **Lanes & self-calibration:** HLS colour mask (white/yellow paint) → Canny edges → probabilistic Hough transform → length-weighted line fit per side, smoothed over time. Parallel lane lines meet at the **vanishing point**, whose image row is the horizon, so the camera calibrates itself (smoothed, clamped ±12 % around the preset). Lane pixels are back-projected with the same pinhole model into metres, giving 3D lanes, lane width (validated: ~3.4–4.0 m on the highway clips vs. 3.7 m real) and the ego offset used for lane-departure warning.
6. **Weather-aware risk:** night ×1.3, rain ×1.5, fog ×1.7 on the TTC and distance thresholds (longer stopping distance means warn earlier).
7. **Projective texture mapping:** for each road pixel (X, Z) the shader computes where it appears in the camera image, `u = cx + f·X/Z`, `v = v_h + f·h/Z`, and samples the live video frame there. Seen from the top camera this is a real-time bird's-eye view (inverse perspective mapping). Objects that aren't flat get stretched, which shows the flat-road assumption visually.
8. **Ego-motion (visual odometry):** for each candidate distance *d* driven since the last frame, the previous road image is warped with the ground-plane model (`dy' = dy / (1 − d·dy/(f·h))`) and compared with the current one; the best *d* / Δt is our speed. Only 2D texture votes (structure-tensor weight), because a lane line slides along itself and can't show forward motion (aperture problem). Detected road users are masked out. Dash-length aliases are rejected by a physics window (≤ 7 m/s² change between frames). Camera shake and turning come from phase correlation of the band around the horizon; the horizontal shift is the yaw rate.
9. **Headings:** ground velocity = relative velocity + ego motion (`vx + ω·z`, `vz + v − ω·x`). A heading is only trusted when the object really moves (> 2 m/s for vehicles), road vehicles are pulled toward the road axis, a reversal (same-way ↔ oncoming) needs 0.7 s of evidence and then snaps; parked vehicles keep their heading or get one from their silhouette. Models are placed by their near face (the box bottom is the nearest point), not their centre.
10. **Visual simulation:** Three.js renders the twin. Positions are interpolated with frame-rate-independent exponential smoothing, so the view runs at 60 fps even when vision runs at ~8–12 fps. The risk field is a fragment shader that sums an anisotropic Gaussian per object, centred ahead along its velocity and stretched by its speed, then maps it through an amber→red ramp with animated iso-contours.

## Limitations (say these in the viva, it shows understanding)

- Assumes a flat road and a roughly level camera; hills and pitch changes bias distance.
- Ego speed comes from the video only: it needs visible road texture. Fog, night, a camera pointing at the sky, or a vehicle right in front at our speed covering the road make it unreliable (on the Udacity clip it reads ~120 km/h, but sags while a car ahead fills the view).
- Camera intrinsics are approximate (FOV guessed); calibrating them would improve accuracy.
- Constant-velocity prediction doesn't model braking or turning intent.
- Auto-rickshaw recognition needs YOLO to put at least a weak (≥ 0.10) vehicle box on the auto; autos it doesn't box at all are still missed. CLIP adds ~70 ms per crop on a CPU, so each track is checked only twice, in a background thread (labels appear ~0.5 s after a track starts). Fine-tuning on an Indian dataset (IDD, IIIT-Hyderabad) is the proper fix.
- Rider fusion can over-merge in very dense, close-range two-wheeler swarms.
- Potholes and unmarked speed breakers need a trained model: future work.
- Classical lane detection needs painted lanes; on worn city markings it finds nothing and the horizon falls back to the preset.
- Future work: learned depth (Depth Anything V2), learned lane detection, evaluation on KITTI ground truth (incl. the ego-speed estimate against its GPS/IMU).
