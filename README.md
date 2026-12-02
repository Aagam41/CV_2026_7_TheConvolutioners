# Small-Object Detection and Tracking in UAV (VisDrone) Videos

**CV 2026 – 7: The Convolutioners** · CSE 641 (Computer Vision) · Ahmedabad University · M.Tech CSE (2025–2027). Author: Aagam Sheth (AU2544006).

## Overview

This project tackles **small-object detection and multi-object tracking** in UAV (drone) footage using the VisDrone dataset. We compare a progression of pipelines:

1. **YOLOv8n + BotSort** – baseline; misses small objects.
2. **YOLO11 + BotSort** – better detection, but still struggles with small targets and ID switches.
3. **YOLO11 + SAHI + BotSort** – SAHI slicing improves small-object detection, but tracking becomes unstable.
4. **YOLO11 + SAHI + BotSort + Siamese ReID** – best tracking stability (fewer ID switches).

## Demo videos (`results/videos/`)

| File                      | Pipeline                          | Observation                                             |
| ------------------------- | --------------------------------- | ------------------------------------------------------- |
| `01_botsort_baseline.mp4` | YOLOv8n + BotSort                 | Baseline; cannot identify small objects.                |
| `02_normal_yolo.mp4`      | YOLO11 + BotSort                  | Better detection, still misses small targets.           |
| `03_sahi_improved.mp4`    | YOLO11 + SAHI + BotSort           | SAHI helps small objects, but tracking is bad/unstable. |
| `04_our_ml_pipeline.mp4`  | YOLO11 + SAHI + BotSort + Siamese | Best tracking; fewer ID switches.                       |

## Code (`code/`)

- `detector.py`, `visdrone_utils.py`, `track_visdrone.py`, `eval_visdrone.py`, `evaluate_mot.py`, `boxmot_visdrone_eval.py`, `test_detector.py`
- `siamese_botsort/` – Siamese ReID network (model, training, cropping, BoT-SORT integration, evaluation).
- `dataset/visdrone.yaml` – dataset config.
- `README.md` – original code notes.

Model weights (`.pt`/`.pth`), the VisDrone dataset, and generated runs are intentionally excluded (see `.gitignore`).

## Reports (`results/reports/`)

- `mid_sem/` – mid-semester report and presentation.
- `end_sem/` – end-semester report and presentation.
- `weekly/` – weekly progress reports.

## Running the code

```bash
cd code
pip install ultralytics sahi boxmot torch torchvision opencv-python numpy pandas
python track_visdrone.py   # detection + tracking
python eval_visdrone.py   # evaluation
```

Train the Siamese ReID model:

```bash
cd code/siamese_botsort
python train.py
```

## Dataset

VisDrone (UAV detection & tracking) — download from the official VisDrone repository and update paths in the scripts/config. The dataset is not included in this repository.

## License

See `LICENSE`. Code released for academic/research use.

## Contributors

<!-- readme: collaborators,contributors -start -->
<!-- readme: collaborators,contributors -end -->
