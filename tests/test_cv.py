import numpy as np
import pandas as pd

import src.cv as cv


class _ConstantModel:
    def __init__(self, fitted_lengths=None):
        self.fitted_lengths = fitted_lengths

    def fit(self, train_df):
        if self.fitted_lengths is not None:
            self.fitted_lengths.append(len(train_df))
        return self

    def predict(self, df):
        return np.full(len(df), 200.0)


def _labeled_frame(row_count=20):
    posted_rate = np.full(row_count, 200.0)
    if row_count >= 11:
        posted_rate[9:11] = [800.0, 40.0]
    return pd.DataFrame(
        {
            "equipment": ["Dry Van"] * row_count,
            "distance": [100.0] * row_count,
            "posted_rate": posted_rate,
        }
    )


def _daily_frame():
    dates = pd.date_range("2025-01-01", "2025-10-31", freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "pickup": ["A"] * len(dates),
            "delivery": ["B"] * len(dates),
            "equipment": ["Dry Van"] * len(dates),
            "distance": [100.0] * len(dates),
            "posted_rate": [200.0] * len(dates),
        }
    )


def _city_frame():
    dates = pd.date_range("2025-01-01", "2025-10-31", freq="D")
    cities = [f"City {number}" for number in range(8)]
    lanes = [(cities[i], cities[j]) for i in range(8) for j in range(i + 1, 8)]
    return pd.DataFrame(
        [
            {
                "date": date,
                "pickup": pickup,
                "delivery": delivery,
                "equipment": "Dry Van",
                "distance": 100.0,
                "posted_rate": 200.0,
            }
            for date in dates
            for pickup, delivery in lanes
        ]
    )


def test_evaluate_model_fits_fresh_models_and_uses_train_flagger_for_clean_rows():
    frame = _labeled_frame()
    fitted_lengths = []

    def make_model():
        return _ConstantModel(fitted_lengths)

    folds = [
        (frame.index[:8], frame.index[8:12]),
        (frame.index[:12], frame.index[12:]),
    ]
    results = cv.evaluate_model(make_model, frame, folds)

    assert fitted_lengths == [8, 12]
    assert results["n_train"].tolist() == [8, 12]
    assert results["n_test"].tolist() == [4, 8]
    assert results["clean_mae"].tolist() == [0.0, 0.0]


def test_run_matrix_writes_long_results_and_prints_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(cv, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(cv, "_model_factory", lambda _: _ConstantModel)

    results = cv.run_matrix(_daily_frame())

    assert len(results) == 12
    assert results["model"].nunique() == 4
    assert (tmp_path / "cv_results.csv").is_file()
    assert pd.read_csv(tmp_path / "cv_results.csv").shape[0] == 12


def test_run_ablation_writes_all_feature_combinations(tmp_path, monkeypatch):
    captured_options = []

    class _AblationModel(_ConstantModel):
        def __init__(self, noise_treatment, feature_options=None):
            super().__init__()
            captured_options.append((noise_treatment, feature_options.copy()))

    monkeypatch.setattr(cv, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(cv, "LGBMRateModel", _AblationModel)

    results = cv.run_ablation(_daily_frame())

    assert len(results) == 27
    assert results["model"].nunique() == 9
    assert set(results["model"]) == {
        "baseline",
        "mi1_q1_geo1",
        "mi1_q1_geo0",
        "mi1_q0_geo1",
        "mi1_q0_geo0",
        "mi0_q1_geo1",
        "mi0_q1_geo0",
        "mi0_q0_geo1",
        "mi0_q0_geo0",
    }
    assert len(captured_options) == 24
    assert {treatment for treatment, _ in captured_options} == {"drop_flagged"}
    assert len({tuple(sorted(options.items())) for _, options in captured_options}) == 8
    assert results["clean_bias_pct"].eq(0.0).all()
    assert (tmp_path / "ablation_results.csv").is_file()
    assert pd.read_csv(tmp_path / "ablation_results.csv").shape[0] == 27


def test_model_factory_can_select_final_feature_preset():
    model = cv._model_factory("drop_flagged", "final")()

    assert model.feature_preset == "final"
    assert model.feature_options["use_market_index"] is False
    assert model.feature_options["use_quote_signal"] is False


def test_trailing_rate_check_evaluates_both_presets_and_writes_results(
    tmp_path,
    monkeypatch,
):
    captured_options = []

    class _TrailingModel(_ConstantModel):
        def __init__(
            self,
            noise_treatment,
            feature_preset,
            feature_options=None,
        ):
            super().__init__()
            captured_options.append(
                (noise_treatment, feature_preset, feature_options)
            )

    monkeypatch.setattr(cv, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(cv, "LGBMRateModel", _TrailingModel)

    results = cv.run_trailing_rate_check(_daily_frame())

    assert len(results) == 9
    assert set(results["model"]) == {"baseline", "final", "final_trailing90"}
    assert captured_options == [
        ("drop_flagged", "final", None)
    ] * 3 + [
        ("drop_flagged", "final", {"use_trailing_rate": True})
    ] * 3
    assert (tmp_path / "trailing_rate_results.csv").is_file()


def test_city_holdout_writes_results_and_leakage_demo_returns_both_splits(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(cv, "OUTPUT_DIR", tmp_path)

    city_results = cv.city_holdout_check(
        _city_frame(),
        _ConstantModel,
        seeds=range(2),
    )
    leakage_results = cv.leakage_demo(_daily_frame(), _ConstantModel)

    assert len(city_results) == 2
    assert city_results["held_out_cities"].nunique() == 2
    assert (tmp_path / "city_holdout_results.csv").is_file()
    assert leakage_results["split"].tolist() == ["random", "last_time_fold"]
    assert leakage_results["clean_mae"].tolist() == [0.0, 0.0]
