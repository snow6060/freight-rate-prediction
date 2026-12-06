import numpy as np
import pandas as pd
import pytest

from src.models import BaselineModel, LGBMRateModel


def _training_frame() -> pd.DataFrame:
    row_count = 90
    equipment = np.resize(["Dry Van", "Flatbed", "Reefer"], row_count)
    rate_per_mile = np.full(row_count, 2.0)
    rate_per_mile[-2:] = [8.0, 0.4]
    distance = np.full(row_count, 100.0)
    return pd.DataFrame(
        {
            "load_id": range(row_count),
            "pickup": ["A"] * row_count,
            "delivery": ["B"] * row_count,
            "pickup_lat": np.zeros(row_count),
            "pickup_lon": np.zeros(row_count),
            "delivery_lat": np.zeros(row_count),
            "delivery_lon": np.ones(row_count),
            "distance": distance,
            "equipment": equipment,
            "weight": np.linspace(20_000.0, 40_000.0, row_count),
            "date": pd.date_range("2025-01-01", periods=row_count, freq="D"),
            "market_index": np.linspace(90.0, 110.0, row_count),
            "quote_signal": np.linspace(0.0, 1.0, row_count),
            "posted_rate": rate_per_mile * distance,
        }
    )


def test_baseline_predicts_dollars_without_target_at_prediction_time():
    train = _training_frame()
    model = BaselineModel().fit(train)
    predict_frame = train.iloc[:6].drop(columns="posted_rate")

    predictions = model.predict(predict_frame)

    np.testing.assert_allclose(predictions, np.full(6, 200.0))
    assert np.isfinite(predictions).all()
    assert (predictions >= 1.0).all()


@pytest.mark.parametrize(
    ("treatment", "objective"),
    [
        ("all_l2", "regression"),
        ("drop_flagged", "regression"),
        ("all_huber", "huber"),
    ],
)
def test_lgbm_rate_model_predicts_dollars_and_reports_gain(
    treatment,
    objective,
):
    train = _training_frame()
    feature_options = None
    if treatment == "all_l2":
        feature_options = {
            "use_market_index": False,
            "use_quote_signal": True,
            "use_day_of_week": False,
            "use_coordinates": False,
        }
    model = LGBMRateModel(
        treatment,
        params={
            "n_estimators": 8,
            "min_child_samples": 2,
            "num_leaves": 7,
            "n_jobs": 1,
            "learning_rate": 0.1,
        },
        feature_options=feature_options,
    )

    assert model.fit(train) is model
    predictions = model.predict(train.iloc[:10].drop(columns="posted_rate"))
    importance = model.feature_importance()

    assert predictions.shape == (10,)
    assert np.isfinite(predictions).all()
    assert (predictions >= 1.0).all()
    assert importance["gain"].is_monotonic_decreasing
    assert importance["feature"].is_unique
    assert model._model.booster_.params["objective"] == objective
    assert model._model.get_params()["learning_rate"] == 0.1
    if treatment == "all_l2":
        assert "quote_signal" in model._model.booster_.feature_name()
        assert "market_index" not in model._model.booster_.feature_name()
    if treatment == "all_huber":
        assert model._model.booster_.params["alpha"] == 0.15


def test_lgbm_rate_model_rejects_unknown_noise_treatment():
    with pytest.raises(ValueError, match="noise_treatment"):
        LGBMRateModel("unknown")


def test_lgbm_rate_model_exposes_original_and_final_feature_presets():
    original = LGBMRateModel("drop_flagged")
    final = LGBMRateModel("drop_flagged", feature_preset="final")

    assert original.feature_options == {
        "use_market_index": True,
        "use_quote_signal": False,
        "use_coordinates": True,
        "use_day_of_week": True,
    }
    assert final.feature_options == {
        "use_market_index": False,
        "use_quote_signal": False,
        "use_coordinates": True,
        "use_day_of_week": True,
    }
