# Face Analysis System (`face-analysis`)

[![Offline Hygiene CI](https://github.com/DoDucDat642004/face-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/DoDucDat642004/face-analysis/actions/workflows/ci.yml)

**Face Detection · Appearance Re-ID Tracking · Emotion · Gender · Race · Age · Normalized Analytics**

## Overview

**Face Analysis System** (`face-analysis`) is a modular multi-task computer vision pipeline supporting **static images**, **video files**, and **live webcam / RTSP streams**:

- **Face Detection**: Fine-tuned **YOLOv11n** exported to **OpenVINO** (`640×640`).
- **Confirmed Multi-Face Tracking & Re-ID**: Purified library **SORT** (7D constant-velocity Kalman + Hungarian IoU) augmented with post-Kalman frame-bounds clamping, strict `min_hits` track confirmation, and illumination-invariant spatial + chromaticity **appearance Re-ID** to prevent identity fragmentation across head motion or brief occlusions.
- **Emotion Classification**: Custom 1-channel `112×112` **EfficientNet-B0 + Spatial Attention** (`angry`, `fear`, `happy`, `neutral`, `sad`, `surprise`), served via TorchScript (`emotion/model/model_emotion.pt`).
- **Gender · Race · Age Prediction**: Multi-task `112×112` **EfficientNet-B0 + Spatial Attention** (`Male`/`Female`; `White`, `Black`, `Latino_Hispanic`, `Asian`, `Indian`; ordinal age bins `0-9`, `10-19`, `20-29`, `30-39`, `40-59`, `60+`), served via TorchScript (`gender_race_age/model/model_gra.pt`).
- **Normalized Analytics & Exports**: Strictly separates entity-level person aggregates (`people_summary.csv`, `People` Excel sheet) from frame-level observations (`emotion_timeline.csv`, `Timeline` Excel sheet) alongside headless `Agg` charts.

## Architecture

- `face_analysis/core/`: Canonical domain core — `labels.py` (shared taxonomy & alias normalization), `records.py` (`PersonTrackHistory`, `PersonAggregate`, `FrameObservation`, `AnalysisReport`), `attention.py` (`SpatialAttention`), `device.py`, `models.py`, `sort.py`, `tracker.py`, `transforms.py`, `visualize.py`.
- `face_analysis/runners/`: Unified frame & stream execution (`pipeline.py`, `image_runner.py`, `video_runner.py`, `camera_runner.py`).
- `face_analysis/analysis/`: Typed aggregation, charts, and rectangular exports (`statistics.py`, `export_csv.py`, `export_excel.py`).
- `face_analysis/core/safe_http.py`: SSRF-safe, redirect-free, 10 MiB-bounded public HTTP(S) image fetcher blocking loopback, RFC1918, link-local, and cloud metadata IPs.
- `emotion/`, `gender_race_age/`, `yolo/`: Model definitions, `weights_only=True` / TorchScript loaders, and standalone inference entrypoints.
- `tests/`: Behavioral & live TorchScript E2E test suite (**28 passing tests** (compatible through PyTorch 2.16+) across module boundaries, SSRF guards, LRU-bounded Re-ID `_gallery`, Kalman bounds, and CSV/Excel/chart schemas).

## Installation

```bash
git clone https://github.com/DoDucDat642004/face-analysis.git
cd face-analysis
pip install -r requirements.txt
```

## Usage

### Static Image Mode

```bash
python -m face_analysis.main --mode image --input ./input/images/image.jpg --output ./output/image/
```

### Video File Mode

```bash
python -m face_analysis.main --mode video --input ./input/videos/video.mp4 --output ./output/video/
```

### Live Camera / RTSP Mode

```bash
python -m face_analysis.main --mode camera --input 0 --output ./output/camera/
```

## Output Artifacts

Each run writes normalized reports and charts to `--output`:

- `people_summary.json` — structured `{"people": [...], "timeline": [...]}` report
- `people_summary.csv` — rectangular entity table (`1` row per confirmed `person_id`)
- `emotion_timeline.csv` — frame-level observation log (`1` row per frame detection, video/camera modes)
- `people_summary.xlsx` — multi-sheet workbook (`People`, `Emotion`, `Gender`, `Race`, `Age`, `Emotion_confidence`, `Timeline`)
- `statistics_counts.png`, `statistics_percent.png`, `emotion_gender.png`, `emotion_gender_heatmap.png`, `emotion_age_heatmap.png`, `emotion_race_heatmap.png`, `emotion_confidence.png`, `emotion_timeline.png`

## Running Tests

```bash
pytest -q
# or with stdlib unittest:
python3 -m unittest discover -s tests -v
```

## Model Artifacts & Zero-LFS Packaging

Runtime inference is self-contained out of the box with zero Git LFS requirement (`~47 MB` total `.git` pack size, every tracked blob `< 20 MB`):

- `yolo/model/yolo11n_openvino_model/` (`10.43 MB`)
- `emotion/model/model_emotion.pt` (`18.50 MiB` TorchScript)
- `gender_race_age/model/model_gra.pt` (`18.33 MiB` TorchScript)

Large training-resume checkpoints containing AdamW optimizer states (`best_emotion.pth`, `best_model.pt`) and raw Kaggle training archives (`emotions.zip`, `gra.zip`) were purged from local Git history via `git filter-repo` and are excluded via `.gitignore` (update `origin/main` with `--force-with-lease` when publishing the rewritten Zero-LFS history).

## Credits & Demo Sources

- Demo video source: https://www.youtube.com/watch?v=YzcawvDGe4Y
- Demo image dataset: https://www.kaggle.com/datasets/canomercik/wider-face-dataset-for-yolov12-format (`test/images/0_Parade_Parade_0_119.jpg`)
- SORT baseline algorithm: https://github.com/abewley/sort (`GPL-3.0`)
