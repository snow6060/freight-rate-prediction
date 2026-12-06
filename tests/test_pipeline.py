import subprocess
import sys

import pytest

import src.pipeline as pipeline


def test_pipeline_runs_all_stages_in_order(tmp_path, monkeypatch):
    executed = []

    def fake_run(command, cwd, check):
        executed.append((command, cwd, check))

    monkeypatch.setattr(pipeline, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(pipeline.subprocess, "run", fake_run)

    pipeline.run_pipeline()

    assert [entry[0][1:] for entry in executed] == [
        ["-m", "src.cv", "--matrix"],
        ["-m", "src.cv", "--shift"],
        ["-m", "src.cv", "--cities", "drop_flagged"],
        ["-m", "src.cv", "--leakage", "drop_flagged"],
        ["-m", "src.predict"],
        [
            "score.py",
            "--predictions",
            "validation_predictions.csv",
            "--december-predictions",
            "december_predictions.csv",
        ],
    ]
    assert all(entry[0][0] == sys.executable for entry in executed)
    assert all(entry[1] == tmp_path and entry[2] is True for entry in executed)


def test_pipeline_stops_after_a_failed_stage(monkeypatch):
    executed = []

    def fail_first(command, cwd, check):
        executed.append(command)
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(pipeline.subprocess, "run", fail_first)
    steps = [
        ("first", [sys.executable, "-m", "src.cv", "--matrix"]),
        ("second", [sys.executable, "score.py"]),
    ]

    with pytest.raises(subprocess.CalledProcessError):
        pipeline.run_pipeline(steps)

    assert len(executed) == 1