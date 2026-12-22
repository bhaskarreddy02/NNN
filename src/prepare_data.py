"""Detect largest person with YOLOv8n, crop/pad/resize to 224x224, and split by person or source video."""

from __future__ import annotations

import argparse
import random
import re
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from sklearn.model_selection import GroupShuffleSplit
from ultralytics import YOLO

from results_store import update_results


def load_config(config_path: Path) -> dict:
    """Load YAML configuration from disk."""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    """Fix random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> str:
    """Return 'cuda' if GPU is available, otherwise 'cpu'."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def crop_pad_resize(
    frame: np.ndarray,
    box_xyxy: tuple[float, float, float, float],
    pad_ratio: float = 0.10,
    target_size: int = 224,
) -> np.ndarray:
    """Crop person box with padding, pad to square, and resize to target_size x target_size."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box_xyxy
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    px = bw * pad_ratio
    py = bh * pad_ratio

    cx1 = max(0, int(np.floor(x1 - px)))
    cy1 = max(0, int(np.floor(y1 - py)))
    cx2 = min(w, int(np.ceil(x2 + px)))
    cy2 = min(h, int(np.ceil(y2 + py)))

    crop = frame[cy1:cy2, cx1:cx2]
    ch, cw = crop.shape[:2]
    if ch == 0 or cw == 0:
        return cv2.resize(frame, (target_size, target_size), interpolation=cv2.INTER_AREA)

    side = max(ch, cw)
    top = (side - ch) // 2
    bottom = side - ch - top
    left = (side - cw) // 2
    right = side - cw - left

    square = cv2.copyMakeBorder(
        crop, top, bottom, left, right, borderType=cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )
    interp = cv2.INTER_AREA if side >= target_size else cv2.INTER_LINEAR
    return cv2.resize(square, (target_size, target_size), interpolation=interp)


def extract_group_id(frame_path: Path, split_by: str) -> str:
    """Extract person or source-video group ID from filename `<person>_<loc>_<clip>_f000000.jpg`."""
    video_stem = re.sub(r"_f\d+$", "", frame_path.stem)
    if split_by == "person":
        return video_stem.split("_")[0]
    return video_stem


def split_by_group(
    items: list[tuple[Path, np.ndarray]],
    val_ratio: float,
    split_by: str,
    seed: int,
) -> tuple[list[tuple[Path, np.ndarray]], list[tuple[Path, np.ndarray]], str]:
    """Split (frame_path, processed_img) list into train/val without group leakage."""
    if not items:
        return [], [], split_by

    used_mode = split_by
    groups = [extract_group_id(p, used_mode) for p, _ in items]
    unique_groups = sorted(set(groups))

    if len(unique_groups) < 2 and used_mode == "person":
        # Fall back to source-video grouping if only one person is present.
        video_groups = [extract_group_id(p, "video") for p, _ in items]
        if len(set(video_groups)) >= 2:
            print("  [WARN] Only 1 unique person found; falling back to splitting by source video.")
            used_mode = "video"
            groups = video_groups
            unique_groups = sorted(set(groups))

    if len(unique_groups) < 2:
        print("  [WARN] Fewer than 2 groups available; assigning all samples to train (0 to val).")
        return items, [], used_mode

    splitter = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    indices = np.arange(len(items))
    train_idx, val_idx = next(splitter.split(indices, groups=groups))

    train_items = [items[i] for i in train_idx]
    val_items = [items[i] for i in val_idx]
    return train_items, val_items, used_mode


def save_sample_grid(
    samples: list[tuple[str, str, str, np.ndarray]],
    out_path: Path,
    max_items: int = 16,
) -> None:
    """Save a grid of sample preprocessed crops for visual label verification."""
    if not samples:
        return

    chosen = samples[:max_items]
    cols = 4
    rows = int(np.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.0, rows * 3.2))
    axes_arr = np.atleast_1d(axes).ravel()

    for ax in axes_arr:
        ax.axis("off")

    for ax, (split_name, cls_name, fname, img_bgr) in zip(axes_arr, chosen):
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(img_rgb)
        ax.set_title(f"{cls_name} ({split_name})\n{fname[:22]}", fontsize=8)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess frames and create leakage-free train/val splits.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml")
    parser.add_argument(
        "--already-cropped",
        action="store_true",
        help="Skip YOLOv8n detection (use when input images are already tight person crops)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    device = get_device()

    frames_root = Path(cfg["paths"]["frames_dir"])
    splits_root = Path(cfg["paths"]["splits_dir"])
    outputs_root = Path(cfg["paths"]["outputs_dir"])
    outputs_root.mkdir(parents=True, exist_ok=True)

    classes: list[str] = cfg["classes"]
    prep_cfg = cfg["prepare_data"]
    yolo_model_name = prep_cfg["yolo_model"]
    yolo_conf = float(prep_cfg["yolo_conf"])
    person_cls_id = int(prep_cfg["person_class_id"])
    pad_ratio = float(prep_cfg["pad_ratio"])
    image_size = int(prep_cfg["image_size"])
    val_ratio = float(prep_cfg["val_ratio"])
    split_by = str(prep_cfg["split_by"])

    print(f"Using device: {device} | YOLOv8 model: {yolo_model_name} | split_by: {split_by} | already_cropped: {args.already_cropped}")
    detector = None if args.already_cropped else YOLO(yolo_model_name)

    no_det_log: list[str] = []
    grid_samples: list[tuple[str, str, str, np.ndarray]] = []
    summary_counts: dict[str, dict[str, int]] = {"train": {}, "val": {}}

    for cls in classes:
        cls_frames_dir = frames_root / cls
        frame_paths = sorted(cls_frames_dir.glob("*.jpg")) if cls_frames_dir.exists() else []

        for split_name in ("train", "val"):
            out_dir = splits_root / split_name / cls
            out_dir.mkdir(parents=True, exist_ok=True)
            for old_img in out_dir.glob("*.jpg"):
                old_img.unlink()

        print(f"\n=== Class: {cls} ({len(frame_paths)} raw frames) ===")
        if not frame_paths:
            print(f"  [INFO] No frames found in {cls_frames_dir}. Run extract_frames.py first.")
            summary_counts["train"][cls] = 0
            summary_counts["val"][cls] = 0
            continue

        processed: list[tuple[Path, np.ndarray]] = []
        for fpath in frame_paths:
            img = cv2.imread(str(fpath))
            if img is None:
                no_det_log.append(f"{cls}/{fpath.name} (unreadable)")
                continue

            if args.already_cropped:
                h, w = img.shape[:2]
                cropped = crop_pad_resize(img, (0.0, 0.0, float(w), float(h)), pad_ratio=0.0, target_size=image_size)
            else:
                assert detector is not None
                results = detector.predict(
                    source=img,
                    conf=yolo_conf,
                    classes=[person_cls_id],
                    device=device,
                    verbose=False,
                )
                boxes = results[0].boxes if results else None
                if boxes is None or len(boxes) == 0:
                    no_det_log.append(f"{cls}/{fpath.name}")
                    continue

                xyxy = boxes.xyxy.cpu().numpy()
                areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
                best_box = tuple(float(v) for v in xyxy[int(np.argmax(areas))])
                cropped = crop_pad_resize(img, best_box, pad_ratio=pad_ratio, target_size=image_size)
            processed.append((fpath, cropped))

        train_items, val_items, used_mode = split_by_group(
            processed, val_ratio=val_ratio, split_by=split_by, seed=int(cfg["seed"])
        )

        for split_name, items in (("train", train_items), ("val", val_items)):
            out_dir = splits_root / split_name / cls
            for fpath, cropped in items:
                cv2.imwrite(str(out_dir / fpath.name), cropped)
            summary_counts[split_name][cls] = len(items)

        train_groups = sorted({extract_group_id(p, used_mode) for p, _ in train_items})
        val_groups = sorted({extract_group_id(p, used_mode) for p, _ in val_items})
        print(f"  Detected person in {len(processed)}/{len(frame_paths)} frames.")
        print(f"  Split ({used_mode}): train={len(train_items)} (groups={train_groups}), "
              f"val={len(val_items)} (groups={val_groups})")

        # Collect balanced samples for visual grid.
        for fpath, cropped in train_items[:4]:
            grid_samples.append(("train", cls, fpath.name, cropped))
        for fpath, cropped in val_items[:4]:
            grid_samples.append(("val", cls, fpath.name, cropped))

    log_path = outputs_root / "no_detection_log.txt"
    with log_path.open("w", encoding="utf-8") as f:
        for line in no_det_log:
            f.write(line + "\n")

    print("\n=== Summary ===")
    print(f"Train counts: {summary_counts['train']}")
    print(f"Val counts:   {summary_counts['val']}")
    print(f"Frames with no person detection: {len(no_det_log)} (logged to {log_path})")

    if grid_samples:
        grid_path = outputs_root / "sample_grid.png"
        save_sample_grid(grid_samples, grid_path)
        print(f"Saved sample grid to {grid_path}")
    else:
        print("No processed frames available; skipped sample_grid.png.")

    update_results(
        outputs_root,
        "prepare_data",
        {
            "split_by": split_by,
            "train_counts": summary_counts["train"],
            "val_counts": summary_counts["val"],
            "no_detection_count": len(no_det_log),
            "sample_grid": "sample_grid.png" if grid_samples else None,
        },
    )


if __name__ == "__main__":
    main()
