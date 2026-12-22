"""Evaluate the trained model on validation splits and held-out test videos separately."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets
from ultralytics import YOLO
import yaml

from prepare_data import crop_pad_resize, extract_group_id
from results_store import update_results
from train import build_model, build_transforms, get_device, set_seed


def load_config(config_path: Path) -> dict:
    """Load YAML configuration from disk."""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_confusion_matrix(
    cm: np.ndarray,
    classes: list[str],
    title: str,
    out_path: Path,
) -> None:
    """Plot and save a confusion matrix."""
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        ylabel="True label",
        xlabel="Predicted label",
        title=title,
    )
    thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_misclassified_grid(
    items: list[tuple[np.ndarray, str, str, float, str]],
    out_path: Path,
    max_items: int = 16,
) -> None:
    """Save a grid of misclassified images (img_rgb, true_lbl, pred_lbl, conf, name)."""
    if not items:
        return
    chosen = items[:max_items]
    cols = 4
    rows = int(np.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.1, rows * 3.3))
    axes_arr = np.atleast_1d(axes).ravel()

    for ax in axes_arr:
        ax.axis("off")

    for ax, (img_rgb, true_lbl, pred_lbl, conf, name) in zip(axes_arr, chosen):
        ax.imshow(img_rgb)
        ax.set_title(f"T:{true_lbl} | P:{pred_lbl} ({conf:.2f})\n{name[:22]}", fontsize=8)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def check_leakage_and_shortcuts(splits_root: Path, classes: list[str]) -> None:
    """Check for person/video overlap between train and val, and location imbalance across classes."""
    print("\n[CHECK] Accuracy is near 100% — auditing for data leakage and background shortcuts:")

    for split_mode in ("person", "video"):
        train_groups: set[str] = set()
        val_groups: set[str] = set()
        for cls in classes:
            for p in (splits_root / "train" / cls).glob("*.jpg"):
                train_groups.add(extract_group_id(p, split_mode))
            for p in (splits_root / "val" / cls).glob("*.jpg"):
                val_groups.add(extract_group_id(p, split_mode))
        overlap = sorted(train_groups & val_groups)
        if overlap:
            print(f"  [WARN] {split_mode.upper()} leakage detected between train and val: {overlap}")
        else:
            print(f"  [OK] No {split_mode} overlap between train and val.")

    # Check location token (<person>_<location>_<clip>) overlap across classes
    class_locations: dict[str, set[str]] = {}
    for cls in classes:
        locs: set[str] = set()
        for split in ("train", "val"):
            for p in (splits_root / split / cls).glob("*.jpg"):
                stem = re.sub(r"_f\d+$", "", p.stem)
                parts = stem.split("_")
                if len(parts) >= 2:
                    locs.add(parts[1])
        class_locations[cls] = locs

    if len(classes) == 2:
        c0, c1 = classes[0], classes[1]
        only_c0 = sorted(class_locations[c0] - class_locations[c1])
        only_c1 = sorted(class_locations[c1] - class_locations[c0])
        if only_c0 or only_c1:
            print(f"  [WARN] Location imbalance detected (potential background shortcut):")
            if only_c0:
                print(f"         Locations only in '{c0}': {only_c0}")
            if only_c1:
                print(f"         Locations only in '{c1}': {only_c1}")
        else:
            print("  [OK] Both classes share the same recorded locations.")


def print_metrics(y_true: list[int], y_pred: list[int], classes: list[str], header: str) -> float:
    """Compute and print accuracy, precision, recall, F1, and confusion matrix."""
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    print(f"\n=== {header} ===")
    print(f"Samples:   {len(y_true)}")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f} (macro)")
    print(f"Recall:    {rec:.4f} (macro)")
    print(f"F1-score:  {f1:.4f} (macro)")
    print("\nPer-class report:")
    print(classification_report(y_true, y_pred, target_names=classes, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    print("Confusion Matrix (rows=true, cols=pred):")
    print(cm)
    return acc


def evaluate_validation(
    model: torch.nn.Module,
    val_dir: Path,
    splits_root: Path,
    outputs_root: Path,
    classes: list[str],
    image_size: int,
    batch_size: int,
    device: torch.device,
    near_perfect_thresh: float,
    max_grid: int,
) -> None:
    """Evaluate model on the validation ImageFolder split."""
    if not val_dir.exists():
        print(f"[INFO] Validation directory not found: {val_dir}")
        return

    _, val_tf = build_transforms(image_size)
    val_ds = datasets.ImageFolder(val_dir, transform=val_tf)
    if len(val_ds) == 0:
        print("[INFO] Validation split is empty.")
        return

    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    y_true: list[int] = []
    y_pred: list[int] = []
    misclassified: list[tuple[np.ndarray, str, str, float, str]] = []

    sample_idx = 0
    model.eval()
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            logits = model(images)
            probs = F.softmax(logits, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)

            for i in range(len(labels)):
                t = int(labels[i].item())
                p = int(preds[i])
                y_true.append(t)
                y_pred.append(p)

                if t != p:
                    img_path, _ = val_ds.samples[sample_idx]
                    img_rgb = np.array(Image.open(img_path).convert("RGB"))
                    misclassified.append((
                        img_rgb,
                        classes[t],
                        classes[p],
                        float(probs[i, p]),
                        Path(img_path).name,
                    ))
                sample_idx += 1

    acc = print_metrics(y_true, y_pred, classes, "Validation Results")
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    cm_path = outputs_root / "confusion_matrix_val.png"
    save_confusion_matrix(cm, classes, "Validation Confusion Matrix", cm_path)
    print(f"Saved validation confusion matrix to {cm_path}")

    if misclassified:
        grid_path = outputs_root / "misclassified_val.png"
        save_misclassified_grid(misclassified, grid_path, max_items=max_grid)
        print(f"Saved {len(misclassified)} misclassified validation images to {grid_path}")
    else:
        print("No misclassified validation images.")

    if acc >= near_perfect_thresh:
        check_leakage_and_shortcuts(splits_root, classes)

    update_results(
        outputs_root,
        "validation",
        {
            "samples": len(y_true),
            "accuracy": round(acc, 6),
            "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 6),
            "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 6),
            "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6),
            "confusion_matrix": cm.tolist(),
            "classes": classes,
            "misclassified_count": len(misclassified),
            "confusion_matrix_plot": "confusion_matrix_val.png",
            "misclassified_plot": "misclassified_val.png" if misclassified else None,
        },
    )


def evaluate_heldout_videos(
    model: torch.nn.Module,
    test_videos_dir: Path,
    outputs_root: Path,
    classes: list[str],
    cfg: dict,
    device: torch.device,
) -> None:
    """Evaluate model on held-out test videos separately from validation."""
    if not test_videos_dir.exists():
        print(f"\n[INFO] Held-out test directory not found: {test_videos_dir}")
        print("       Place unused test videos in data/test_videos/{standing,walking}/ to evaluate them separately.")
        return

    valid_exts = {e.lower() for e in cfg["extract_frames"]["video_extensions"]}
    prep_cfg = cfg["prepare_data"]
    eval_cfg = cfg["evaluate"]
    image_size = int(prep_cfg["image_size"])
    pad_ratio = float(prep_cfg["pad_ratio"])
    yolo_conf = float(prep_cfg["yolo_conf"])
    person_cls_id = int(prep_cfg["person_class_id"])
    interval_sec = float(eval_cfg["test_frame_interval_sec"])

    videos_by_class: list[tuple[int, Path]] = []
    for cls_idx, cls in enumerate(classes):
        cls_dir = test_videos_dir / cls
        if cls_dir.exists():
            for vp in sorted(cls_dir.iterdir()):
                if vp.is_file() and vp.suffix.lower() in valid_exts:
                    videos_by_class.append((cls_idx, vp))

    if not videos_by_class:
        print(f"\n[INFO] No held-out test videos found in {test_videos_dir}/{{standing,walking}}.")
        return

    detector = YOLO(prep_cfg["yolo_model"])
    _, val_tf = build_transforms(image_size)
    yolo_device = "cuda" if torch.cuda.is_available() else "cpu"

    y_true: list[int] = []
    y_pred: list[int] = []
    misclassified: list[tuple[np.ndarray, str, str, float, str]] = []
    video_true: list[int] = []
    video_pred: list[int] = []

    print(f"\n=== Held-Out Test Videos ({len(videos_by_class)} videos) ===")
    model.eval()

    for cls_idx, vp in videos_by_class:
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            print(f"  [WARN] Could not open {vp}")
            continue

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or np.isnan(fps):
            fps = 30.0
        step = max(1, int(round(fps * interval_sec)))

        frame_preds: list[int] = []
        frame_idx = 0
        while True:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            res = detector.predict(
                source=frame, conf=yolo_conf, classes=[person_cls_id], device=yolo_device, verbose=False
            )
            boxes = res[0].boxes if res else None
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
                best_box = tuple(float(v) for v in xyxy[int(np.argmax(areas))])
                crop_bgr = crop_pad_resize(frame, best_box, pad_ratio=pad_ratio, target_size=image_size)
                crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                tensor = val_tf(Image.fromarray(crop_rgb)).unsqueeze(0).to(device)

                with torch.no_grad():
                    probs = F.softmax(model(tensor), dim=1).cpu().numpy()[0]
                pred_idx = int(probs.argmax())
                y_true.append(cls_idx)
                y_pred.append(pred_idx)
                frame_preds.append(pred_idx)

                if pred_idx != cls_idx:
                    misclassified.append((
                        crop_rgb,
                        classes[cls_idx],
                        classes[pred_idx],
                        float(probs[pred_idx]),
                        f"{vp.stem}_f{frame_idx}",
                    ))
            frame_idx += step
        cap.release()

        if frame_preds:
            vid_acc = sum(1 for p in frame_preds if p == cls_idx) / len(frame_preds)
            maj_pred = int(np.bincount(frame_preds, minlength=len(classes)).argmax())
            video_true.append(cls_idx)
            video_pred.append(maj_pred)
            print(f"  {vp.name} (true={classes[cls_idx]}): frames={len(frame_preds)} | "
                  f"frame_acc={vid_acc:.4f} | majority_pred={classes[maj_pred]}")
        else:
            print(f"  [WARN] {vp.name}: 0 person detections.")

    if not y_true:
        print("[INFO] No person detections in held-out test videos.")
        return

    print_metrics(y_true, y_pred, classes, "Held-Out Test Results (Frame-Level)")
    if video_true:
        vid_level_acc = accuracy_score(video_true, video_pred)
        print(f"Held-Out Video-Level Majority-Vote Accuracy: {vid_level_acc:.4f} ({len(video_true)} videos)")

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    cm_path = outputs_root / "confusion_matrix_test.png"
    save_confusion_matrix(cm, classes, "Held-Out Test Confusion Matrix", cm_path)
    print(f"Saved held-out test confusion matrix to {cm_path}")

    if misclassified:
        grid_path = outputs_root / "misclassified_test.png"
        save_misclassified_grid(misclassified, grid_path, max_items=int(eval_cfg["max_misclassified_grid"]))
        print(f"Saved {len(misclassified)} misclassified test frames to {grid_path}")

    update_results(
        outputs_root,
        "heldout_test",
        {
            "videos_evaluated": len(video_true),
            "frames_evaluated": len(y_true),
            "frame_accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
            "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 6),
            "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 6),
            "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6),
            "video_majority_accuracy": round(float(accuracy_score(video_true, video_pred)), 6) if video_true else None,
            "confusion_matrix": cm.tolist(),
            "classes": classes,
            "misclassified_count": len(misclassified),
            "confusion_matrix_plot": "confusion_matrix_test.png",
            "misclassified_plot": "misclassified_test.png" if misclassified else None,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained model on validation and held-out test videos.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml")
    parser.add_argument("--test-dir", type=Path, default=None, help="Override held-out test videos directory")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    device = get_device()

    models_root = Path(cfg["paths"]["models_dir"])
    splits_root = Path(cfg["paths"]["splits_dir"])
    outputs_root = Path(cfg["paths"]["outputs_dir"])
    test_dir = args.test_dir or Path(cfg["paths"]["test_videos_dir"])
    best_model_path = models_root / "best_model.pth"

    if not best_model_path.exists():
        print(f"[INFO] Model checkpoint not found: {best_model_path}")
        print("       Run train.py after preparing data, then re-run evaluate.py.")
        return

    ckpt = torch.load(best_model_path, map_location=device, weights_only=False)
    classes: list[str] = ckpt["classes"]
    image_size = int(ckpt.get("image_size", cfg["prepare_data"]["image_size"]))

    model = build_model(
        num_classes=len(classes),
        dropout=float(cfg["train"]["dropout"]),
        pretrained=False,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    evaluate_validation(
        model=model,
        val_dir=splits_root / "val",
        splits_root=splits_root,
        outputs_root=outputs_root,
        classes=classes,
        image_size=image_size,
        batch_size=int(cfg["train"]["batch_size"]),
        device=device,
        near_perfect_thresh=float(cfg["evaluate"]["near_perfect_threshold"]),
        max_grid=int(cfg["evaluate"]["max_misclassified_grid"]),
    )

    evaluate_heldout_videos(
        model=model,
        test_videos_dir=test_dir,
        outputs_root=outputs_root,
        classes=classes,
        cfg=cfg,
        device=device,
    )


if __name__ == "__main__":
    main()
