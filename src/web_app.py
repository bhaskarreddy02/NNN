"""Interactive web dashboard for preserved results and live image/video activity inference."""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import cv2
from flask import Flask, jsonify, render_template, request, send_from_directory
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from ultralytics import YOLO
import yaml

from prepare_data import crop_pad_resize
from train import build_model, build_transforms, get_device


ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "config.yaml"


def load_config() -> dict[str, Any]:
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_box_color(label: str) -> tuple[int, int, int]:
    if label == "Uncertain":
        return (0, 165, 255)
    if label.lower() == "walking":
        return (0, 200, 0)
    return (255, 160, 0)


class InferenceEngine:
    """Lazy-loaded YOLOv8n + MobileNetV3-Small engine for web requests."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.device = get_device()
        self.yolo_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.detector: YOLO | None = None
        self.classifier: torch.nn.Module | None = None
        self.classes: list[str] = list(cfg["classes"])
        self.image_size = int(cfg["prepare_data"]["image_size"])
        self._loaded_mtime: float | None = None

    def model_path(self) -> Path:
        return ROOT_DIR / self.cfg["paths"]["models_dir"] / "best_model.pth"

    def ensure_loaded(self) -> tuple[bool, str]:
        ckpt_path = self.model_path()
        if not ckpt_path.exists():
            return False, f"Model checkpoint not found at {ckpt_path}. Run src/train.py first."

        mtime = ckpt_path.stat().st_mtime
        if self.detector is None:
            self.detector = YOLO(self.cfg["prepare_data"]["yolo_model"])

        if self.classifier is None or self._loaded_mtime != mtime:
            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            self.classes = ckpt["classes"]
            self.image_size = int(ckpt.get("image_size", self.image_size))
            model = build_model(
                num_classes=len(self.classes),
                dropout=float(self.cfg["train"]["dropout"]),
                pretrained=False,
            ).to(self.device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            self.classifier = model
            self._loaded_mtime = mtime
        return True, "ok"


app = Flask(__name__, template_folder="templates")
CFG = load_config()
ENGINE = InferenceEngine(CFG)


@app.after_request
def add_cors_headers(response):
    """Allow cross-origin requests from the Vercel frontend."""
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


@app.route("/")
def index() -> str:
    return render_template("index.html")


@app.route("/outputs/<path:filename>")
def serve_output(filename: str):
    outputs_dir = ROOT_DIR / CFG["paths"]["outputs_dir"]
    return send_from_directory(outputs_dir, filename)


@app.route("/api/status")
def api_status():
    cfg = load_config()
    outputs_dir = ROOT_DIR / cfg["paths"]["outputs_dir"]
    results_path = outputs_dir / "results.json"

    results: dict[str, Any] = {}
    if results_path.exists():
        try:
            with results_path.open("r", encoding="utf-8") as f:
                results = json.load(f)
        except (json.JSONDecodeError, OSError):
            results = {}

    plot_names = [
        "sample_grid.png",
        "training_curves.png",
        "confusion_matrix_val.png",
        "misclassified_val.png",
        "confusion_matrix_test.png",
        "misclassified_test.png",
    ]
    existing_plots = {
        name: f"/outputs/{name}?t={int((outputs_dir / name).stat().st_mtime)}"
        for name in plot_names
        if (outputs_dir / name).exists()
    }

    videos = []
    if outputs_dir.exists():
        for vp in sorted(outputs_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True):
            videos.append({
                "name": vp.name,
                "url": f"/outputs/{vp.name}?t={int(vp.stat().st_mtime)}",
                "size_mb": round(vp.stat().st_size / (1024 * 1024), 2),
            })

    return jsonify({
        "device": str(ENGINE.device),
        "model_ready": ENGINE.model_path().exists(),
        "classes": cfg["classes"],
        "config": cfg,
        "results": results,
        "plots": existing_plots,
        "videos": videos,
        "file_counts": _get_dataset_file_counts(cfg),
    })


def _get_dataset_file_counts(cfg: dict[str, Any]) -> dict[str, dict[str, int]]:
    """Count uploaded files in raw_videos, frames, and test_videos per class."""
    counts: dict[str, dict[str, int]] = {}
    for key, dir_key in (
        ("raw_videos", "raw_videos_dir"),
        ("frames", "frames_dir"),
        ("test_videos", "test_videos_dir"),
    ):
        base = ROOT_DIR / cfg["paths"][dir_key]
        counts[key] = {}
        for cls in cfg["classes"]:
            cls_dir = base / cls
            counts[key][cls] = sum(1 for p in cls_dir.iterdir() if p.is_file()) if cls_dir.exists() else 0
    return counts


@app.route("/api/upload_data", methods=["POST"])
def api_upload_data():
    cfg = load_config()
    target = request.form.get("target", "raw_videos")
    cls = request.form.get("class_name", "")
    if cls not in cfg["classes"]:
        return jsonify({"error": f"Invalid class '{cls}'."}), 400

    dir_map = {
        "raw_videos": ROOT_DIR / cfg["paths"]["raw_videos_dir"] / cls,
        "frames": ROOT_DIR / cfg["paths"]["frames_dir"] / cls,
        "test_videos": ROOT_DIR / cfg["paths"]["test_videos_dir"] / cls,
    }
    if target not in dir_map:
        return jsonify({"error": f"Invalid target '{target}'."}), 400

    files = request.files.getlist("files")
    if not files:
        return jsonify({"error": "No files selected."}), 400

    dest_dir = dir_map[target]
    dest_dir.mkdir(parents=True, exist_ok=True)
    saved_names: list[str] = []

    for f in files:
        if not f.filename:
            continue
        safe_name = Path(f.filename).name
        if target == "frames":
            # Convert non-jpg images (e.g. png/webp) to .jpg so prepare_data.py picks them up.
            raw_bytes = np.frombuffer(f.read(), dtype=np.uint8)
            img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
            if img is None:
                continue
            out_name = f"{Path(safe_name).stem}.jpg"
            cv2.imwrite(str(dest_dir / out_name), img)
            saved_names.append(out_name)
        else:
            f.save(dest_dir / safe_name)
            saved_names.append(safe_name)

    return jsonify({
        "saved": saved_names,
        "count": len(saved_names),
        "file_counts": _get_dataset_file_counts(cfg),
    })


@app.route("/api/run_pipeline", methods=["POST"])
def api_run_pipeline():
    cfg = load_config()
    body = request.get_json(silent=True) or {}
    step = body.get("step", "all")

    counts = _get_dataset_file_counts(cfg)
    has_raw_videos = sum(counts["raw_videos"].values()) > 0

    step_scripts = {
        "extract": ["src/extract_frames.py"],
        "prepare": ["src/prepare_data.py"],
        "train": ["src/train.py"],
        "evaluate": ["src/evaluate.py"],
        "all": (
            ["src/extract_frames.py", "src/prepare_data.py", "src/train.py", "src/evaluate.py"]
            if has_raw_videos
            else ["src/prepare_data.py", "src/train.py", "src/evaluate.py"]
        ),
    }
    if step not in step_scripts:
        return jsonify({"error": f"Unknown step '{step}'."}), 400

    logs: list[str] = []
    for script in step_scripts[step]:
        logs.append(f"$ {sys.executable} {script}")
        proc = subprocess.run(
            [sys.executable, script],
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
        )
        if proc.stdout:
            logs.append(proc.stdout.strip())
        if proc.stderr:
            logs.append(proc.stderr.strip())
        if proc.returncode != 0:
            return jsonify({"error": f"{script} failed (exit {proc.returncode})", "log": "\n".join(logs)}), 500

    return jsonify({"status": "ok", "log": "\n".join(logs), "file_counts": _get_dataset_file_counts(cfg)})


@app.route("/api/predict_image", methods=["POST"])
def api_predict_image():
    ok, msg = ENGINE.ensure_loaded()
    if not ok:
        return jsonify({"error": msg}), 400

    if "file" not in request.files:
        return jsonify({"error": "No image file uploaded."}), 400
    file = request.files["file"]
    raw_bytes = np.frombuffer(file.read(), dtype=np.uint8)
    frame = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"error": "Could not decode uploaded image."}), 400

    prep_cfg = CFG["prepare_data"]
    infer_cfg = CFG["infer"]
    pad_ratio = float(prep_cfg["pad_ratio"])
    yolo_conf = float(prep_cfg["yolo_conf"])
    person_cls = int(prep_cfg["person_class_id"])
    conf_thresh = float(infer_cfg["confidence_threshold"])
    _, val_tf = build_transforms(ENGINE.image_size)

    assert ENGINE.detector is not None and ENGINE.classifier is not None
    res = ENGINE.detector.predict(
        source=frame, conf=yolo_conf, classes=[person_cls], device=ENGINE.yolo_device, verbose=False
    )
    boxes = res[0].boxes if res else None
    detections = []

    if boxes is not None and len(boxes) > 0:
        xyxy_list = boxes.xyxy.cpu().numpy()
        tensors = []
        coords = []
        for box in xyxy_list:
            crop_bgr = crop_pad_resize(
                frame, tuple(float(v) for v in box), pad_ratio=pad_ratio, target_size=ENGINE.image_size
            )
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            tensors.append(val_tf(Image.fromarray(crop_rgb)))
            coords.append([int(round(v)) for v in box])

        batch = torch.stack(tensors).to(ENGINE.device)
        with torch.no_grad():
            probs_batch = F.softmax(ENGINE.classifier(batch), dim=1).cpu().numpy()

        for (x1, y1, x2, y2), probs in zip(coords, probs_batch):
            pred_idx = int(probs.argmax())
            conf = float(probs[pred_idx])
            label = "Uncertain" if conf < conf_thresh else ENGINE.classes[pred_idx]
            color = get_box_color(label)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            text = f"{label} ({conf:.2f})"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            ty = max(th + 8, y1 - 6)
            cv2.rectangle(frame, (x1, ty - th - 6), (x1 + tw + 6, ty + 4), color, -1)
            cv2.putText(frame, text, (x1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
            detections.append({
                "box": [x1, y1, x2, y2],
                "label": label,
                "confidence": round(conf, 4),
                "probabilities": {c: round(float(p), 4) for c, p in zip(ENGINE.classes, probs)},
            })

    outputs_dir = ROOT_DIR / CFG["paths"]["outputs_dir"]
    outputs_dir.mkdir(parents=True, exist_ok=True)
    out_name = f"web_img_{int(time.time())}.jpg"
    cv2.imwrite(str(outputs_dir / out_name), frame)

    return jsonify({
        "detections": detections,
        "annotated_url": f"/outputs/{out_name}",
    })


@app.route("/api/predict_video", methods=["POST"])
def api_predict_video():
    ok, msg = ENGINE.ensure_loaded()
    if not ok:
        return jsonify({"error": msg}), 400

    if "file" not in request.files:
        return jsonify({"error": "No video file uploaded."}), 400
    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "Empty filename."}), 400

    outputs_dir = ROOT_DIR / CFG["paths"]["outputs_dir"]
    uploads_dir = outputs_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    ts = int(time.time())
    in_path = uploads_dir / f"upload_{ts}_{Path(file.filename).name}"
    file.save(in_path)

    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        return jsonify({"error": "Could not open uploaded video."}), 400

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if src_fps <= 0 or np.isnan(src_fps):
        src_fps = 30.0

    out_name = f"web_vid_{ts}_annotated.mp4"
    out_path = outputs_dir / out_name
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), float(src_fps), (width, height))

    prep_cfg = CFG["prepare_data"]
    infer_cfg = CFG["infer"]
    pad_ratio = float(prep_cfg["pad_ratio"])
    yolo_conf = float(prep_cfg["yolo_conf"])
    person_cls = int(prep_cfg["person_class_id"])
    tracker_cfg = str(infer_cfg["tracker"])
    smooth_window = int(infer_cfg["smooth_window"])
    conf_thresh = float(infer_cfg["confidence_threshold"])
    _, val_tf = build_transforms(ENGINE.image_size)

    assert ENGINE.detector is not None and ENGINE.classifier is not None
    track_probs: dict[int, deque[np.ndarray]] = defaultdict(lambda: deque(maxlen=smooth_window))
    track_labels: dict[int, list[str]] = defaultdict(list)
    frame_count = 0
    t_all = time.perf_counter()

    try:
        while True:
            t_frame = time.perf_counter()
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            res = ENGINE.detector.track(
                source=frame,
                persist=True,
                tracker=tracker_cfg,
                conf=yolo_conf,
                classes=[person_cls],
                device=ENGINE.yolo_device,
                verbose=False,
            )
            boxes = res[0].boxes if res else None
            if boxes is not None and len(boxes) > 0:
                xyxy_list = boxes.xyxy.cpu().numpy()
                id_list = boxes.id.int().cpu().tolist() if boxes.id is not None else [-1] * len(xyxy_list)
                tensors = []
                meta = []
                for box, tid in zip(xyxy_list, id_list):
                    crop_bgr = crop_pad_resize(
                        frame, tuple(float(v) for v in box), pad_ratio=pad_ratio, target_size=ENGINE.image_size
                    )
                    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                    tensors.append(val_tf(Image.fromarray(crop_rgb)))
                    meta.append(([int(round(v)) for v in box], int(tid)))

                batch = torch.stack(tensors).to(ENGINE.device)
                with torch.no_grad():
                    probs_batch = F.softmax(ENGINE.classifier(batch), dim=1).cpu().numpy()

                for (x1, y1, x2, y2), tid, probs in zip([m[0] for m in meta], [m[1] for m in meta], probs_batch):
                    if tid >= 0:
                        track_probs[tid].append(probs)
                        smoothed = np.mean(track_probs[tid], axis=0)
                    else:
                        smoothed = probs
                    pred_idx = int(smoothed.argmax())
                    conf = float(smoothed[pred_idx])
                    label = "Uncertain" if conf < conf_thresh else ENGINE.classes[pred_idx]
                    track_labels[tid].append(label)
                    color = get_box_color(label)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    prefix = f"ID {tid} | " if tid >= 0 else ""
                    text = f"{prefix}{label} ({conf:.2f})"
                    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    ty = max(th + 8, y1 - 6)
                    cv2.rectangle(frame, (x1, ty - th - 6), (x1 + tw + 6, ty + 4), color, -1)
                    cv2.putText(frame, text, (x1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

            inst_fps = 1.0 / max(1e-6, time.perf_counter() - t_frame)
            cv2.putText(frame, f"FPS: {inst_fps:.1f}", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
            writer.write(frame)
            frame_count += 1
    finally:
        cap.release()
        writer.release()

    avg_fps = frame_count / max(1e-6, time.perf_counter() - t_all)
    summary = {
        str(tid): {lbl: lbls.count(lbl) for lbl in set(lbls)}
        for tid, lbls in track_labels.items()
    }
    return jsonify({
        "frames_processed": frame_count,
        "avg_fps": round(avg_fps, 2),
        "tracks": summary,
        "annotated_url": f"/outputs/{out_name}",
    })


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the Standing/Walking results & inference web app.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
