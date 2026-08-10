from __future__ import annotations

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent

SRC_DIR = PROJECT_ROOT / "src"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
SCORER_OUTPUT_DIR = PROJECT_ROOT / "scorer_results"
SCORE_PATH = PROJECT_ROOT / "score.py"


def run_step(command: list[str], label: str) -> None:
    print("\n" + "=" * 60)
    print(label)
    print("=" * 60)

    subprocess.run(
        command,
        check=True,
        cwd=PROJECT_ROOT,
    )


def main() -> None:
    python = sys.executable

    if not SCORE_PATH.is_file():
        raise FileNotFoundError(f"score.py not found: {SCORE_PATH}")

    run_step(
        [python, str(SRC_DIR / "train.py")],
        "1. Training models",
    )

    run_step(
        [python, str(SRC_DIR / "predict_validation.py")],
        "2. Generating validation predictions",
    )

    run_step(
        [python, str(SRC_DIR / "predict_december.py")],
        "3. Generating December predictions",
    )

    run_step(
        [
            python,
            str(SCORE_PATH),
            "--predictions",
            str(OUTPUT_DIR / "validation_predictions.csv"),
            "--december-predictions",
            str(OUTPUT_DIR / "december_chart_inputs.csv"),
            "--output-dir",
            str(SCORER_OUTPUT_DIR),
        ],
        "4. Running official scorer",
    )

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print("\nGenerated:")
    print(OUTPUT_DIR / "validation_predictions.csv")
    print(OUTPUT_DIR / "december_chart_inputs.csv")
    print(SCORER_OUTPUT_DIR / "candidate_december.png")


if __name__ == "__main__":
    main()