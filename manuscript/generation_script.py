from __future__ import annotations

from neutrosense_npls.artifacts import generate_manuscript_artifacts


def main() -> None:
    summary = {
        "mae": 0.0,
        "near_threshold_mae": 0.0,
        "hit_rate": 0.0,
        "false_alarm_rate": 0.0,
    }
    paths = generate_manuscript_artifacts("manuscript/artifacts", summary)
    print("Generated artifacts:")
    for key, values in paths.items():
        for value in values:
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
