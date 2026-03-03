# Neutrosense NPLS

Reliability-aware multi-block latent modeling for environmental sensing using NPLS and PNPLS workflows.

## What This Package Provides
- QC-to-neutrosophic mapping (`Truth`, `Indeterminacy`, `Falsity`)
- Reliability-weighted NPLS and precision-weighted PNPLS estimators
- Leakage-safe blocked split generation for site/time data
- Threshold-centric evaluation metrics for exceedance decisions
- Drift monitoring with falsity-like health scores
- CLI pipeline that emits logs and manuscript artifacts

## Install
```bash
pip install -e .
```

## Quick Start (CLI)
```bash
python -m neutrosense_npls run-demo --model npls
```

Outputs:
- `outputs/demo_summary.json`
- `logs/runs/run_events.jsonl`
- `logs/stats/stat_events.jsonl`
- `manuscript/artifacts/tables/*.csv`
- `manuscript/artifacts/figures/*.png`

## Minimal Python Example
```python
import numpy as np
from neutrosense_npls import NPLSRegressor

X_blocks = {
    "iot": np.random.randn(100, 4),
    "eo": np.random.randn(100, 5),
    "met": np.random.randn(100, 3),
}
y = 2 * X_blocks["iot"][:, 0] - X_blocks["eo"][:, 1] + np.random.randn(100)

model = NPLSRegressor(n_components=2).fit(X_blocks, y)
pred = model.predict(X_blocks)
```

## Tests
```bash
python -m pytest -q
```

## Phase Artifacts
- Proposal validation report: `reports/PHASE0_DOR_REPORT.md`
- Specs: `specs/A1.md` ... `specs/A5.md`
- Task graph: `tasks.yaml`
- Governance: `TRACEABILITY.csv`, `LITERATURE.bib`, `REPRODUCIBILITY.md`, `preregistration.json`
