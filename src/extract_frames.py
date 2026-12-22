"""Extract spaced-out, non-duplicate frames from raw videos for each class."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml


def load_config(config_path: Path) -> dict:
    """Load YAML configuration from disk."""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def to_small_gray(frame: np.ndarray, size: tuple[int, int] = (64, 64)) -> np.ndarray:
    """Convert a BGR frame to a small grayscale array for near-duplicate checks."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA).astype(np.float32)


def get_video_info(video_path: Path) -> tuple[float, int]:
    """Return (fps, frame_count) for a video file."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0.0, 0
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps):
        fps = 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return float(fps), max(0, frame_count)


def allocate_budgets(video_infos: list[tuple[Path, float, int]], target: int) -> list[int]:
    """Allocate per-video frame budgets proportionally to video duration."""
    durations = [max(1.0, count / fps) if count > 0 else 0.0 for _, fps, count in video_infos]
    total_dur = sum(durations)
    if total_dur <= 0:
        return [0] * len(video_infos)

    raw = [target * (d / total_dur) for d in durations]
    budgets = [int(x) for x in raw]
    for i, d in enumerate(durations):
        if d > 0 and budgets[i] == 0:
            budgets[i] = 1

    # Adjust to match target as closely as possible without zeroing active videos.
    diff = target - sum(budgets)
    if diff > 0:
        order = sorted(range(len(raw)), key=lambda i: raw[i] - budgets[i], reverse=True)
        for idx in order[:diff]:
            budgets[idx] += 1
    elif diff < 0:
        order = sorted(range(len(raw)), key=lambda i: raw[i] - budgets[i])
        for idx in order:
            if diff == 0:
                break
            if budgets[idx] > 1:
                budgets[idx] -= 1
                diff += 1
    return budgets


def extract_from_video(
    video_path: Path,
    out_dir: Path,
    budget: int,
    min_interval_sec: float,
    mad_threshold: float,
) -> tuple[int, int]:
    """Sample spaced-out frames from one video, skipping near-duplicates."""
    if budget <= 0:
        return 0, 0

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  [WARN] Could not open video: {video_path}")
        return 0, 0

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps):
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    min_step = max(1, int(round(fps * min_interval_sec)))
    if total_frames > 0:
        step = max(min_step, total_frames // budget)
    else:
        step = min_step

    saved = 0
    skipped_dup = 0
    prev_small: np.ndarray | None = None
    frame_idx = 0

    while saved < budget:
        if total_frames > 0 and frame_idx >= total_frames:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        curr_small = to_small_gray(frame)
        if prev_small is not None:
            mad = float(np.mean(np.abs(curr_small - prev_small)))
            if mad < mad_threshold:
                skipped_dup += 1
                frame_idx += min_step
                continue

        out_name = f"{video_path.stem}_f{frame_idx:06d}.jpg"
        cv2.imwrite(str(out_dir / out_name), frame)
        prev_small = curr_small
        saved += 1
        frame_idx += step

    cap.release()
    return saved, skipped_dup


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract spaced-out frames from raw videos.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml")
    parser.add_argument("--no-clean", action="store_true", help="Keep existing extracted frames in output folders")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_root = Path(cfg["paths"]["raw_videos_dir"])
    frames_root = Path(cfg["paths"]["frames_dir"])
    classes: list[str] = cfg["classes"]
    ext_cfg = cfg["extract_frames"]

    target_per_class = int(ext_cfg["target_per_class"])
    min_interval_sec = float(ext_cfg["min_interval_sec"])
    mad_threshold = float(ext_cfg["duplicate_mad_threshold"])
    valid_exts = {e.lower() for e in ext_cfg["video_extensions"]}

    print(f"Frame extraction settings: target_per_class={target_per_class}, "
          f"min_interval_sec={min_interval_sec}, mad_threshold={mad_threshold}")

    for cls in classes:
        cls_video_dir = raw_root / cls
        cls_out_dir = frames_root / cls
        cls_out_dir.mkdir(parents=True, exist_ok=True)

        videos = sorted(
            p for p in cls_video_dir.iterdir()
            if p.is_file() and p.suffix.lower() in valid_exts
        ) if cls_video_dir.exists() else []

        print(f"\n=== Class: {cls} ===")
        if not videos:
            print(f"  [INFO] No videos found in {cls_video_dir}. Place .mp4 files there and re-run.")
            continue

        if not args.no_clean:
            for old_img in cls_out_dir.glob("*.jpg"):
                old_img.unlink()

        infos = [(v, *get_video_info(v)) for v in videos]
        budgets = allocate_budgets(infos, target_per_class)

        total_saved = 0
        total_dups = 0
        for (v_path, fps, count), budget in zip(infos, budgets):
            saved, dups = extract_from_video(
                video_path=v_path,
                out_dir=cls_out_dir,
                budget=budget,
                min_interval_sec=min_interval_sec,
                mad_threshold=mad_threshold,
            )
            total_saved += saved
            total_dups += dups
            print(f"  {v_path.name}: {count} frames @ {fps:.1f} fps | budget={budget} | saved={saved} | skipped_dup={dups}")

        print(f"  Total saved for '{cls}': {total_saved} (skipped near-duplicates: {total_dups})")


if __name__ == "__main__":
    main()
