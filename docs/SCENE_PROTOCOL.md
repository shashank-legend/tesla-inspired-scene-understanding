# Scene protocol (backend ⇄ frontend contract)

The backend (Python) and the frontend (Three.js) only talk through this JSON format over
the WebSocket at `ws://localhost:8000/ws`. As long as both sides respect it, the vision
team and the graphics team can work independently.

## Coordinate frame

Ego car at the origin, units in **metres**:

- `x`: lateral, positive = to the **right**
- `z`: longitudinal, positive = **ahead**
- `vx`, `vz`: velocity **relative to the ego car** (m/s). `vz < 0` means the object is getting closer.
- `vx_abs`, `vz_abs`: velocity **over the ground** (relative velocity + our own measured motion).
  A parked car has ~0 even while we drive past it; oncoming traffic has `vz_abs < 0`.
- `yaw`: which way the object FACES, radians. `0` = same direction as us, `+pi/2` = moving to
  the right, `pi` = coming toward us.

The frontend maps road `(x, z)` to Three.js `(x, 0, -z)`.

## Browser → server

```json
{"cmd": "load", "source": "sim"}            // synthetic highway traffic
{"cmd": "load", "source": "sim_india"}      // synthetic Indian street (no lanes, autos, cattle)
{"cmd": "load", "source": "drive1.mp4"}     // a file inside /videos
{"cmd": "pause"}
{"cmd": "play"}
{"cmd": "weather", "value": "day"}          // day | night | rain | fog (scales risk thresholds)
```

## Server → browser

```jsonc
{
  "type": "scene",
  "source": "video",            // or "sim"
  "t": 12.433,                  // seconds of VIDEO time
  "frame_idx": 373, "n_frames": 900,
  "proc_ms": 84.2,              // backend processing time for this frame
  "skipped": 2,                 // video frames skipped before this one to stay real-time
  "timing": {"decode": 2, "lanes": 7, "detect": 68, "ego": 25, "india": 1, "track+risk": 1, "encode": 8},  // ms per stage
  "weather": "day",
  "ego": {"speed": 8.3, "kmh": 29.9,           // OUR speed, measured from the video (visual odometry)
          "yaw_rate": -0.04,                   // rad/s, + = turning right
          "moving": true, "quality": 0.9},     // quality: how clearly the road motion was measured
  "perception": {"clip": true, "clip_ms": 70,  // CLIP verifier on? (null in sim)
                 "fixes": {"auto (CLIP)": 2, "passenger merged": 1}},  // corrections made this frame
  "camera": {"w": 1280, "h": 720, "hfov": 58, "f": 1154.6, "cx": 640,
             "horizon_y": 425.1,        // live, self-calibrated from the lane vanishing point
             "height_m": 1.25, "bottom_y": 648, "calibrated": true},   // null in sim
  "lanes": {
    "left":  [[-1.9, 4.2], [-1.9, 6.0], ...],   // lane boundary back-projected to the road (m)
    "right": [[ 1.8, 4.2], ...],                // null if not detected
    "width": 3.7, "offset": -0.15,              // ego offset from lane centre (+ = right)
    "departure": null                           // "left" | "right" when drifting out
  },
  "objects": [
    {
      "id": 7, "cls": "car", "conf": 0.88,   // cls also: auto-rickshaw, cattle, dog, motorcycle, ...
      "riders": 0,              // people on a two-wheeler (rider fusion); 3+ = violation
      "passengers": 0,          // people inside an auto-rickshaw (not pedestrians)
      "x": -0.4, "z": 14.2,     // position of the NEAR face (m); the renderer adds half the length
      "vx": 0.1, "vz": -3.2,    // relative velocity (m/s)
      "vx_abs": 0.1, "vz_abs": 5.1,          // ground velocity (m/s)
      "yaw": 0.02,              // heading, see above
      "state": "moving",        // moving | stopped (in traffic) | parked (static at the roadside)
      "bbox": [512, 300, 690, 420],          // pixels, null in sim
      "path": [[-0.38, 13.4], ...],          // predicted positions every 0.25 s for 3 s
      "ttc": 4.4,               // time-to-collision (s) or null
      "in_path": true,          // will it be in our corridor?
      "risk": 0.47,             // 0..1
      "level": "caution",       // safe | caution | danger
      "reason": "14.2 m ahead · closing 3.2 m/s · TTC 4.4 s"
    }
  ],
  "india": {
    "chaos": {"score": 56.0, "label": "chaotic",          // calm | busy | chaotic | extreme
              "components": {"density": 0.4, "diversity": 0.6, "weaving": 0.3, "vulnerable": 0.5},
              "count": 6, "mix": {"car": 3, "cattle": 3}},
    "virtual_lane": {"points": [[0.2, 3.0], ...], "min_gap": 1.9, "pinch_z": 10.5},  // null when real lanes exist
    "violations": [{"id": 14, "type": "triple riding", "riders": 3, "text": "..."}]
  },
  "summary": {
    "level": "caution",
    "worst_id": 7,
    "alerts": [{"id": 7, "level": "caution", "cls": "car", "reason": "...", "risk": 0.47}]
  },
  "frame": "<base64 JPEG with boxes drawn>"   // null in sim
}
```

Other messages: `{"type": "status", "text": "..."}` and `{"type": "error", "text": "..."}`.
