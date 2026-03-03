from __future__ import annotations

from pathlib import Path

from neutrosense_npls.artifacts import generate_manuscript_artifacts


def test_generate_required_artifacts(tmp_path: Path) -> None:
    out = generate_manuscript_artifacts(
        str(tmp_path),
        {"mae": 1.0, "near_threshold_mae": 1.1, "hit_rate": 0.8, "false_alarm_rate": 0.2},
    )
    assert len(out["tables"]) == 6
    assert len(out["figures"]) == 7
    for path in out["tables"] + out["figures"]:
        assert Path(path).exists()
