from neutrosense_npls.pipeline import PipelineConfig, run_demo_pipeline


def main() -> None:
    summary = run_demo_pipeline(
        PipelineConfig(
            output_dir="outputs",
            log_dir="logs",
            artifacts_dir="manuscript/artifacts",
            model_variant="npls",
            threshold=35.0,
            random_seed=42,
        )
    )
    print("Demo summary:", summary)


if __name__ == "__main__":
    main()
