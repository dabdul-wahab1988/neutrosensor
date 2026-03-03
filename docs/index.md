# Neutrosense NPLS Documentation

## Overview
Neutrosense NPLS is a research-grade package for reliability-aware environmental prediction with multi-block fusion and drift monitoring.

## Main Interfaces
- Python API from `neutrosense_npls`
- CLI entrypoint: `npls-pipeline`

## Primary Workflow
1. Prepare IoT/EO/met blocks with aligned rows.
2. Convert QC signals to neutrosophic channels.
3. Train NPLS or PNPLS model.
4. Evaluate near-threshold and exceedance metrics.
5. Run drift monitoring and export artifacts.

## Links
- Quickstart example: `examples/run_demo.py`
- Reproducibility guide: `REPRODUCIBILITY.md`
