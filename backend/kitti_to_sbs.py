"""Turn a KITTI raw drive into a side-by-side stereo video the dashboard can play.

    python kitti_to_sbs.py PATH/2011_09_26/2011_09_26_drive_0001_sync  ../videos/kitti_0001_sbs.mp4

Reads image_02 (left colour) and image_03 (right colour), writes left|right frames at 10 fps and
prints the presets.json entry to add (KITTI: baseline 0.54 m, ~81 deg HFOV, camera 1.65 m high).
"""
import sys
from pathlib import Path

import cv2


def main(drive: str, out: str):
    d = Path(drive)
    left = sorted((d / "image_02" / "data").glob("*.png"))
    if not left:
        sys.exit(f"no frames in {d}/image_02/data")
    first = cv2.imread(str(left[0]))
    h, w = first.shape[:2]
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (2 * w, h))
    for lp in left:
        l = cv2.imread(str(lp)); r = cv2.imread(str(d / "image_03" / "data" / lp.name))
        vw.write(cv2.hconcat([l, r]))
    vw.release()
    name = Path(out).name
    print(f'Add to videos/presets.json:\n  "{name}": {{"hfov_deg": 81, "height_m": 1.65, "horizon_ratio": 0.5, '
          f'"bottom_crop": 0.98, "stereo_baseline_m": 0.54}}')


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
