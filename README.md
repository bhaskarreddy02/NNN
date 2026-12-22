# Human Activity Classification: Standing vs. Walking

A reproducible computer vision pipeline that detects people with **YOLOv8n**, classifies each person crop as **STANDING** or **WALKING** using **MobileNetV3-Small** (pretrained on ImageNet), and performs tracked, temporally smoothed video/webcam inference with **ByteTrack**.

---

## Project Structure

```text
.
├── config.yaml                 # Central configuration (seeds, paths, hyperparameters)
├── requirements.txt            # Python dependencies
├── .gitignore
├── README.md
├── data/
│   ├── raw_videos/             # Recorded clips: person_location_clip.mp4
│   │   ├── standing/
│   │   └── walking/
│   ├── frames/                 # Sampled non-duplicate frames
│   │   ├── standing/
│   │   └── walking/
│   ├── splits/                 # Leakage-free 224x224 person crops
│   │   ├── train/{standing,walking}/
│   │   └── val/{standing,walking}/
│   └── test_videos/            # Held-out unused videos for final testing (optional)
│       ├── standing/
│       └── walking/
├── models/                     # Saved checkpoints (best_model.pth)
├── outputs/                    # Grids, curves, confusion matrices, annotated videos
└── src/
    ├── extract_frames.py
    ├── prepare_data.py
    ├── train.py
    ├── evaluate.py
    └── infer_video.py
```

---

## Setup

Verified environment:
- **OS**: Windows 11 (`10.0.26300`)
- **Python**: `3.12.5` (`.venv`)
- **Compute**: CPU (`torch 2.16.0+cpu`, `CUDA available: False`); scripts automatically use CUDA if available.

Create and activate the virtual environment, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

All paths, random seeds (`seed: 42`), preprocessing parameters, training hyperparameters, and inference thresholds live in `config.yaml`.

---

## Dataset Description

- **Classes**: `standing`, `walking`
- **Naming convention**: `person_location_clip.mp4` (e.g., `alice_hallway_01.mp4`) inside `data/raw_videos/standing/` and `data/raw_videos/walking/`.
- **Recording guidelines**:
  - Record multiple people, varied backgrounds, lighting, distances, and camera angles.
  - Record **both** `standing` and `walking` in every location to avoid background shortcuts.
  - Keep at least **one video per class completely unused** in `data/test_videos/{standing,walking}/` for final held-out testing.
- **Preprocessing**:
  - `extract_frames.py` samples ~100 spaced-out frames per class (minimum 0.5s apart) and skips near-duplicates using downsampled grayscale MAD.
  - `prepare_data.py` detects the largest person with `YOLOv8n`, crops with 10% padding, pads to square, resizes to `224x224`, logs undetected frames to `outputs/no_detection_log.txt`, and splits ~80/20 `train`/`val` by **person** (falling back to **source video** if only one person is present) using `GroupShuffleSplit` to prevent frame leakage.

---

## Commands

Run the full pipeline in order from the repository root:

```powershell
# 1. Sample spaced-out, non-duplicate frames (~100 per class)
.\.venv\Scripts\python.exe src\extract_frames.py

# 2. Detect/crop largest person, create leakage-free train/val splits, and build sample grid
.\.venv\Scripts\python.exe src\prepare_data.py

# 3. Train MobileNetV3-Small (Phase 1: head only; Phase 2: unfreeze last 3 blocks @ 10x lower LR)
.\.venv\Scripts\python.exe src\train.py

# 4. Evaluate on validation split and held-out test videos separately
.\.venv\Scripts\python.exe src\evaluate.py

# 5. Run tracked, smoothed inference on a video file or webcam index
.\.venv\Scripts\python.exe src\infer_video.py --source path\to\video.mp4
.\.venv\Scripts\python.exe src\infer_video.py --source 0 --show

# 6. Launch the interactive results & inference web dashboard (http://127.0.0.1:5000)
.\.venv\Scripts\python.exe src\web_app.py
```

---

## Results & Sample Screenshots

> **Dataset used**: Balanced subset of **1,000 images** (500 `standing`, 500 `walking`) from Kaggle (`maitam/standing-and-walking-images-dataset`), split 80/20 into **800 train** (`400` standing, `400` walking) and **200 validation** (`100` standing, `100` walking) using `prepare_data.py --already-cropped`.

### Validation Metrics (`evaluate.py`)
- **Accuracy**: `0.9250` (92.5%)
- **Macro Precision**: `0.9254`
- **Macro Recall**: `0.9250`
- **Macro F1-score**: `0.9250`
- **Confusion Matrix** (`rows=true`, `cols=pred` for `[standing, walking]`):
  - `standing`: `94` correct, `6` predicted `walking`
  - `walking`: `91` correct, `9` predicted `standing`
- **Best Validation Loss**: `0.2101` (Phase 2 Epoch 10, early stopped at Epoch 15)
- **Held-out test videos**: Not yet evaluated (`data/test_videos/` not populated).

### Generated Artifacts (`outputs/`)
- **Sample preprocessed crops**: `outputs/sample_grid.png`
- **Training curves (loss & accuracy)**: `outputs/training_curves.png`
- **Validation confusion matrix**: `outputs/confusion_matrix_val.png`
- **Validation misclassified grid (15 images)**: `outputs/misclassified_val.png`
- **Preserved JSON results**: `outputs/results.json`

---

## Limitations

1. **Single-frame ambiguity**: A single static frame cannot show motion. A person captured mid-stride while walking can look identical to someone standing with feet apart, and someone shifting weight while standing can look like a walking stride. Temporal smoothing over 15 frames during video inference reduces flicker but does not give the classifier true motion features.
2. **Background & viewpoint bias**: If one class is recorded predominantly in a specific location, lighting condition, or camera angle, a 2D image classifier can rely on background cues rather than body posture.
3. **Occlusion & detector dependency**: Partial body occlusion or missed `YOLOv8n` person detections prevent classification for those frames.

---

## Future Work

- **Pose-sequence model (keypoints + LSTM)**: Replace or augment the single-frame MobileNetV3-Small classifier with a temporal sequence model. Extract 2D human pose keypoints (e.g., `YOLOv8n-pose` or MediaPipe) over a sliding window of $T$ consecutive frames (e.g., 16–30 frames) and feed the normalized joint trajectories/velocities into an **LSTM** (or GRU / 1D Temporal CNN). This captures actual leg/arm swing motion over time, resolves mid-stride ambiguity, and is far more invariant to clothing and background changes.
