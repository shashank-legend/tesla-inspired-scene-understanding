# Free datasets and how to use them to get closer to a Tesla-style system

Tesla's accuracy comes from learned depth + learned multi-task perception trained on fleet-scale
data. With free data you can get part of the way. **Everything below the "Measured" line is
documentation of a path; the training commands have not been run in this repository** (no GPU here).

## What is already measured in this repo
| Item | Result | Where |
|---|---|---|
| Fused monocular distance vs. best single cue | 15-22 % lower error (synthetic) | `backend/evaluate.py` |
| Stereo depth, 0.54 m baseline | 1.8-2.1 % error at 40-60 m (synthetic) | `backend/evaluate_stereo.py` |
| Neural depth vs. flat-road geometry (Udacity clip) | agrees within 6 % beyond 40 m, reads 35-42 % *farther* at 5-20 m; **which is right is unknown without ground truth** | `backend/compare_depth.py`, `docs/depth_agreement_udacity.json` |
| Neural depth is resolution sensitive | same road pixel: 25.8 m at 224 px input, 21.1 m at 308 px, 15.1 m at 518 px (its training size) | measured while building `perception/depth.py` |
| Cost of neural depth | detector 25-78 ms -> 150-570 ms on a MacBook GPU/CPU mix, so it is **opt-in** (`DEPTH=1`) | measured live |

## Datasets (all free; most need a registration)
| Need | Dataset | Notes |
|---|---|---|
| Detection of road users | **BDD100K** (100k driving videos, 10 classes, weather/night) | Berkeley, free |
| Indian roads | **IDD** (IIIT Hyderabad; auto-rickshaws, animals, unmarked roads), **IDD-Detection** | registration; best fix for the auto-rickshaw/cattle weakness |
| Detection, lanes, 3D | **nuScenes** (mini is small), **Waymo Open**, **Argoverse 2** | registration |
| Stereo depth | **KITTI Stereo 2015**, **DrivingStereo**, **Cityscapes**, **Scene Flow** | KITTI needs registration |
| Metric depth (validation) | **KITTI depth (Eigen split)**, **DDAD** | use `evaluate_neural_depth.py` |
| Lanes | **CULane**, **TuSimple**, **BDD100K lane** | for a learned lane detector (e.g. UFLD, CLRNet) |
| Traffic lights / signs | **Mapillary Traffic Sign**, **LISA**, **BDD100K** | |
| Free-space / drivable area | **BDD100K drivable area**, **Cityscapes** | semantic segmentation, a step towards occupancy |

## Fine-tune the detector on Indian roads (untested here; run on a free Colab/Kaggle GPU)
```bash
pip install ultralytics
# 1. convert IDD-Detection (Pascal-VOC XML) to YOLO format, e.g. with a small script, write idd.yaml:
#    path: /data/idd ; train: images/train ; val: images/val
#    names: {0: person, 1: rider, 2: motorcycle, 3: bicycle, 4: car, 5: truck, 6: bus, 7: autorickshaw, 8: animal}
yolo detect train model=yolo11n.pt data=idd.yaml imgsz=640 epochs=50 batch=16
# 2. point backend/app/config.py (DetectorConfig.model) at runs/detect/train/weights/best.pt
#    and add the new class names to SIZE_PRIORS in config.py
```
Expected gain: a native `autorickshaw` class removes the need for the CLIP workaround.

## Validate before you trust a learned cue
```bash
python backend/evaluate_stereo.py --kitti <KITTI_stereo_2015>/training      # stereo vs lidar GT
python backend/evaluate_neural_depth.py <KITTI_stereo_2015>/training        # neural depth vs lidar GT
```
Set `REL_SIGMA` in `backend/app/perception/depth.py` to the abs-rel you measure.
