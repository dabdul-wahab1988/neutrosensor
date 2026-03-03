from __future__ import annotations

import argparse

from .pipeline import PipelineConfig, run_demo_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="npls-pipeline", description="Neutrosense NPLS pipeline CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("run-demo", help="Run demo pipeline on synthetic data")
    demo.add_argument("--output-dir", default="outputs")
    demo.add_argument("--log-dir", default="logs")
    demo.add_argument("--artifacts-dir", default="manuscript/artifacts")
    demo.add_argument("--model", choices=["npls", "pnpls"], default="npls")
    demo.add_argument("--threshold", type=float, default=35.0)
    demo.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run-demo":
        cfg = PipelineConfig(
            output_dir=args.output_dir,
            log_dir=args.log_dir,
            artifacts_dir=args.artifacts_dir,
            model_variant=args.model,
            threshold=args.threshold,
            random_seed=args.seed,
        )
        run_demo_pipeline(cfg)
        return 0

    parser.error(f"Unsupported command: {args.command}")
    return 2
