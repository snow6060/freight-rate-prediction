import numpy as np
import pandas as pd

from src.shift import (
    adversarial_validation_auc,
    feature_shift_report,
    run_shift_check,
)


def _shift_frames():
    train_count, validation_count = 48, 24
    train = pd.DataFrame(
        {
            "load_id": range(train_count),
            "date": pd.date_range("2025-01-01", periods=train_count, freq="D"),
            "weight": np.linspace(20_000, 40_000, train_count),
            "market_index": np.linspace(0.7, 1.4, train_count),
            "quote_signal": np.linspace(0.0, 1.0, train_count),
            "equipment": np.resize(["Dry Van", "Reefer"], train_count),
            "pickup": np.resize(["A", "B", "C"], train_count),
            "posted_rate": np.linspace(1_000, 2_000, train_count),
        }
    )
    validation = pd.DataFrame(
        {
            "load_id": range(1000, 1000 + validation_count),
            "date": pd.date_range("2025-11-01", periods=validation_count, freq="D"),
            "weight": np.linspace(30_000, 45_000, validation_count),
            "market_index": np.full(validation_count, 0.93),
            "quote_signal": np.full(validation_count, 0.5),
            "equipment": np.resize(["Dry Van", "Flatbed"], validation_count),
            "pickup": np.resize(["A", "D"], validation_count),
        }
    )
    return train, validation


def test_shift_report_covers_shared_features_and_excludes_target_and_id():
    train, validation = _shift_frames()

    report = feature_shift_report(train, validation)

    assert {"date", "weight", "market_index", "quote_signal", "equipment"} <= set(
        report["feature"]
    )
    assert "posted_rate" not in set(report["feature"])
    assert "load_id" not in set(report["feature"])
    market = report.set_index("feature").loc["market_index"]
    assert market["train_mean"] != market["validation_mean"]
    assert report.set_index("feature").loc["equipment", "categorical_tv"] > 0


def test_adversarial_validation_returns_auc_and_shift_runner_writes_report(
    tmp_path,
    monkeypatch,
):
    import src.shift as shift

    train, validation = _shift_frames()
    monkeypatch.setattr(shift, "OUTPUT_DIR", tmp_path)

    auc = adversarial_validation_auc(train, validation)
    report, run_auc = run_shift_check(train, validation)

    assert 0.0 <= auc <= 1.0
    assert run_auc == auc
    assert len(report) > 0
    assert (tmp_path / "feature_shift.csv").is_file()
