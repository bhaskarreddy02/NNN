"""Persist real pipeline counts, metrics, and artifact metadata to outputs/results.json."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


def update_results(outputs_dir: Path, section: str, payload: dict[str, Any]) -> Path:
    """Merge a section update into outputs/results.json."""
    outputs_dir.mkdir(parents=True, exist_ok=True)
    results_path = outputs_dir / "results.json"

    data: dict[str, Any] = {}
    if results_path.exists():
        try:
            with results_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            data = {}

    payload_with_ts = dict(payload)
    payload_with_ts["updated_at"] = datetime.now(timezone.utc).isoformat()
    data[section] = payload_with_ts

    with results_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return results_path
