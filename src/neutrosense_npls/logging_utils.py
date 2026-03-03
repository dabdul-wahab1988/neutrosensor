from __future__ import annotations

import json
from pathlib import Path
from typing import Any


RUN_REQUIRED = {
    "run_id",
    "timestamp_utc",
    "stage",
    "status",
    "duration_ms",
    "data_snapshot_id",
    "model_variant",
}

STAT_REQUIRED = {
    "run_id",
    "metric_name",
    "metric_value",
    "split_type",
    "sample_size",
}


def _validate_fields(event: dict[str, Any], required: set[str]) -> None:
    missing = [k for k in sorted(required) if k not in event]
    if missing:
        raise ValueError(f"Missing required log fields: {missing}")


def _append_jsonl(path: Path, event: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event, ensure_ascii=True) + "\n")
    return str(path)


def log_run_event(log_dir: str, event: dict[str, Any]) -> str:
    """Persist run-level event to JSONL."""
    _validate_fields(event, RUN_REQUIRED)
    path = Path(log_dir) / "runs" / "run_events.jsonl"
    return _append_jsonl(path, event)


def log_stat_event(log_dir: str, event: dict[str, Any]) -> str:
    """Persist statistics-level event to JSONL."""
    _validate_fields(event, STAT_REQUIRED)
    path = Path(log_dir) / "stats" / "stat_events.jsonl"
    return _append_jsonl(path, event)
