# Showcase kit

## Resume bullets (pick 2–3, adapt per person)

- Built a real-time **monocular 3D scene-understanding** system that turns ordinary dashcam video into a live 3D digital twin (YOLO11 + ByteTrack + Kalman filtering), running at ~14 FPS on a laptop CPU.
- Designed a **two-cue monocular distance estimator** (ground-plane geometry fused with object-size priors, reliability-weighted) and a distance-aware Kalman filter for relative velocity estimation.
- Implemented explainable **collision-risk reasoning** (time-to-collision, cut-in prediction, vulnerable-road-user weighting) with human-readable alert justifications.
- Developed a **GPU risk-field shader** in GLSL (anisotropic Gaussian fields advected along predicted motion) and a 60 FPS Three.js visualisation decoupled from the ~10 FPS perception loop via frame-rate-independent interpolation.
- Implemented **self-calibrating camera geometry** by estimating the horizon from lane vanishing points, with lanes back-projected to metric 3D (lane width within ~10% of ground truth) and lane-departure warning.
- Built **real-time inverse perspective mapping** via projective texture mapping in GLSL, producing a live bird's-eye view of the road from a single dashcam.
- Added **weather-aware risk assessment** with day/night/rain/fog environment simulation (dynamic lighting, GPU particle rain).
- Adapted a COCO-trained detector to **Indian roads without retraining**: rider fusion with triple-riding violation detection, auto-rickshaw recognition, stray-cattle hazard modelling, a lane-less **virtual-lane planner**, and a novel **Road Chaos Index** quantifying unstructured traffic.
- Architected a FastAPI + WebSocket streaming backend with a documented JSON scene protocol, enabling parallel development of the perception and graphics modules across a 3-person team.

## LinkedIn post draft

> What if a $20 dashcam could see the road like a self-driving car?
>
> For our Computer Graphics project (theme: *Intelligent Scene Understanding & Visual Simulation*), our team built a Tesla-inspired dashboard that turns a single ordinary dashcam video into a live 3D digital twin of the road. No lidar, no radar, no GPU.
>
> 🔍 Detects and tracks cars, trucks, pedestrians and cyclists (YOLO11 + ByteTrack)
> 📏 Estimates real-world distance from ONE camera by fusing road geometry with known object sizes
> 🧭 Kalman filtering for speed, plus 3-second trajectory prediction
> ⚠️ Explainable alerts: "14 m ahead · closing 3.2 m/s · time-to-collision 4.4 s"
> 🔥 A GPU shader paints a predictive "risk field" on the road showing where danger is heading
> 🛣️ Lane detection that calibrates the camera by itself from the vanishing point
> 🦅 A live bird's-eye view made by projecting the camera image onto the 3D road
> 🌧️ Night / rain / fog simulation, and the warnings adapt to the weather
> 🇮🇳 Built for Indian roads: stray cattle alerts, triple-riding detection, auto-rickshaw recognition, a "virtual lane" for roads with no markings, and a Road Chaos Index that measures how unstructured traffic is
>
> Footage: Udacity (MIT) and Wikimedia Commons contributors Biswarup Ganguly, Fowler&fowler, Oleg Yunakov and Kyoayako (CC BY-SA), plus CC0 clips.
>
> Built with Python, FastAPI, Three.js and GLSL. Thanks to my teammates Shashank and Aneesh! [tag them]
>
> 🎥 Demo below · 💻 Code: [GitHub link]
>
> #ComputerVision #ComputerGraphics #AutonomousDriving #ThreeJS #DeepLearning

## Demo video shot list (60–90 s, use Win+Alt+R or OBS)

1. 0–10 s: chase view on a busy dashcam clip, camera feed visible on the right
2. 10–25 s: press `R` (risk field), a car closes in → banner goes CAUTION → DANGER, risk field glows red
3. 25–40 s: click the alert → inspector shows distance / TTC / reason
4. 40–55 s: tick *Paths*, press `2` for top view (bird's-eye) → ghost trajectories visible
5. 55–70 s: press `3`, orbit around the scene; toggle the risk field off and on
6. End card: architecture line from README + team names
