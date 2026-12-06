from __future__ import annotations

import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def pipeline_steps() -> list[tuple[str, list[str]]]:
    """Return the ordered validation, prediction, and scoring commands."""
    python = sys.executable
    return [
        ("Time-fold model matrix", [python, "-m", "src.cv", "--matrix"]),
        ("Feature shift check", [python, "-m", "src.cv", "--shift"]),
        ("City holdout validation", [python, "-m", "src.cv", "--cities", "drop_flagged"]),
        ("Leakage demonstration", [python, "-m", "src.cv", "--leakage", "drop_flagged"]),
        ("Final predictions", [python, "-m", "src.predict"]),
        (
            "Submission scoring",
            [
                python,
                "score.py",
                "--predictions",
                "validation_predictions.csv",
                "--december-predictions",
                "december_predictions.csv",
            ],
        ),
    ]


def run_pipeline(
    steps: Sequence[tuple[str, list[str]]] | None = None,
) -> None:
    """Run each workflow command in order and stop if any step fails."""
    commands = pipeline_steps() if steps is None else steps
    for description, command in commands:
        print(f"\n==> {description}", flush=True)
        subprocess.run(command, cwd=REPO_ROOT, check=True)


def main() -> None:
    run_pipeline()


if __name__ == "__main__":
    main()