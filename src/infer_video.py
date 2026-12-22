"""Run person detection, ByteTrack tracking, temporal smoothing, and activity classification on video/webcam."""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from ultralytics import YOLO
import yaml

from prepare_data import crop_pad_resize
from train import build_model, build_transforms, get_device, set_seed


def load_config(config_path: Path) -> dict:
    """Load YAML configuration from disk."""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_source(source: str) -> tuple[int | str, str]:
    """Parse video path or webcam index and return (cv2_source, output_stem)."""
    if source.isdigit():
        idx = int(source)
        return idx, f"webcam_{idx}"
    p = Path(source)
    return str(p), p.stem


def get_box_color(label: str) -> tuple[int, int, int]:
    """Return BGR color for bounding box overlay."""
    if label == "Uncertain":
        return (0, 165, 255)  # Orange
    if label.lower() == "walking":
        return (0, 200, 0)    # Green
    return (255, 160, 0)      # Blue-ish


def main() -> None:
    parser = argparse.ArgumentParser(description="Annotate video or webcam with STANDING/WALKING predictions.")
    parser.add_argument("--source", type=str, required=True, help="Path to video file or webcam index (e.g. 0)")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml")
    parser.add_argument("--output", type=Path, default=None, help="Optional output video path in outputs/")
    parser.add_argument("--show", action="store_true", help="Display live annotated window (press q to quit)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    device = get_device()

    models_root = Path(cfg["paths"]["models_dir"])
    outputs_root = Path(cfg["paths"]["outputs_dir"])
    outputs_root.mkdir(parents=True, exist_ok=True)
    best_model_path = models_root / "best_model.pth"

    if not best_model_path.exists():
        print(f"[INFO] Model checkpoint not found: {best_model_path}")
        print("       Train a model with train.py before running infer_video.py.")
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

    prep_cfg = cfg["prepare_data"]
    infer_cfg = cfg["infer"]
    pad_ratio = float(prep_cfg["pad_ratio"])
    yolo_conf = float(prep_cfg["yolo_conf"])
    person_cls_id = int(prep_cfg["person_class_id"])
    tracker_cfg = str(infer_cfg["tracker"])
    smooth_window = int(infer_cfg["smooth_window"])
    conf_thresh = float(infer_cfg["confidence_threshold"])
    show_window = bool(args.show or infer_cfg["show_window"])

    detector = YOLO(prep_cfg["yolo_model"])
    yolo_device = "cuda" if torch.cuda.is_available() else "cpu"
    _, val_tf = build_transforms(image_size)

    cv_source, out_stem = parse_source(args.source)
    cap = cv2.VideoCapture(cv_source)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video source: {args.source}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if src_fps <= 0 or np.isnan(src_fps):
        src_fps = 30.0

    out_path = args.output or (outputs_root / f"{out_stem}_annotated.mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(src_fps),
        (width, height),
    )

    track_probs: dict[int, deque[np.ndarray]] = defaultdict(lambda: deque(maxlen=smooth_window))
    frame_count = 0
    ema_fps = 0.0

    print(f"Running inference on {args.source} -> {out_path} (device={device}, tracker={tracker_cfg}, "
          f"smooth_window={smooth_window}, uncertain<{conf_thresh:.2f})")

    try:
        while True:
            t_start = time.perf_counter()
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            results = detector.track(
                source=frame,
                persist=True,
                tracker=tracker_cfg,
                conf=yolo_conf,
                classes=[person_cls_id],
                device=yolo_device,
                verbose=False,
            )

            boxes = results[0].boxes if results else None
            if boxes is not None and len(boxes) > 0:
                xyxy_list = boxes.xyxy.cpu().numpy()
                id_list = (
                    boxes.id.int().cpu().tolist()
                    if boxes.id is not None
                    else [-1] * len(xyxy_list)
                )

                tensors = []
                meta: list[tuple[tuple[int, int, int, int], int]] = []
                for box, tid in zip(xyxy_list, id_list):
                    x1, y1, x2, y2 = [int(round(v)) for v in box]
                    crop_bgr = crop_pad_resize(
                        frame,
                        tuple(float(v) for v in box),
                        pad_ratio=pad_ratio,
                        target_size=image_size,
                    )
                    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                    tensors.append(val_tf(Image.fromarray(crop_rgb)))
                    meta.append(((x1, y1, x2, y2), int(tid)))

                batch = torch.stack(tensors).to(device)
                with torch.no_grad():
                    probs_batch = F.softmax(model(batch), dim=1).cpu().numpy()

                for (x1, y1, x2, y2), tid, probs in zip(
                    [m[0] for m in meta], [m[1] for m in meta], probs_batch
                ):
                    if tid >= 0:
                        track_probs[tid].append(probs)
                        smoothed = np.mean(track_probs[tid], axis=0)
                    else:
                        smoothed = probs

                    pred_idx = int(smoothed.argmax())
                    conf = float(smoothed[pred_idx])
                    label = "Uncertain" if conf < conf_thresh else classes[pred_idx]
                    color = get_box_color(label)

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    id_prefix = f"ID {tid} | " if tid >= 0 else ""
                    text = f"{id_prefix}{label} ({conf:.2f})"
                    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    ty = max(th + 8, y1 - 6)
                    cv2.rectangle(frame, (x1, ty - th - 6), (x1 + tw + 6, ty + 4), color, -1)
                    cv2.putText(
                        frame,
                        text,
                        (x1 + 3, ty - 2),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )

            dt = max(1e-6, time.perf_counter() - t_start)
            inst_fps = 1.0 / dt
            ema_fps = inst_fps if ema_fps == 0.0 else 0.9 * ema_fps + 0.1 * inst_fps

            cv2.putText(
                frame,
                f"FPS: {ema_fps:.1f}",
                (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            writer.write(frame)
            frame_count += 1

            if show_window:
                cv2.imshow("Standing vs Walking Inference", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
    finally:
        cap.release()
        writer.release()
        if show_window:
            cv2.destroyAllWindows()

    print(f"Processed {frame_count} frames. Saved annotated video to {out_path}")


if __name__ == "__main__":
    main()
