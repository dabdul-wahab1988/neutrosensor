from __future__ import annotations

import json
from pathlib import Path

from neutrosense_npls.logging_utils import log_run_event, log_stat_event


def test_log_files_and_required_fields(tmp_path: Path) -> None:
    run_event = {
        "run_id": "r1",
        "timestamp_utc": "2026-03-03T00:00:00Z",
        "stage": "fit",
        "status": "ok",
        "duration_ms": 10,
        "data_snapshot_id": "d1",
        "model_variant": "npls",
    }
    stat_event = {
        "run_id": "r1",
        "metric_name": "mae",
        "metric_value": 0.1,
        "split_type": "combined",
        "sample_size": 30,
    }

    run_path = Path(log_run_event(str(tmp_path), run_event))
    stat_path = Path(log_stat_event(str(tmp_path), stat_event))
    assert run_path.exists()
    assert stat_path.exists()

    line = run_path.read_text(encoding="utf-8").splitlines()[0]
    parsed = json.loads(line)
    assert parsed["run_id"] == "r1"
