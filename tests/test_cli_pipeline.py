from __future__ import annotations

import json
from pathlib import Path

from neutrosense_npls.cli import main


def test_cli_run_demo_outputs(tmp_path: Path) -> None:
    output_dir = tmp_path / "outputs"
    log_dir = tmp_path / "logs"
    art_dir = tmp_path / "manuscript" / "artifacts"
    rc = main(
        [
            "run-demo",
            "--output-dir",
            str(output_dir),
            "--log-dir",
            str(log_dir),
            "--artifacts-dir",
            str(art_dir),
            "--model",
            "npls",
        ]
    )
    assert rc == 0
    summary_path = output_dir / "demo_summary.json"
    assert summary_path.exists()
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert "summary" in payload
