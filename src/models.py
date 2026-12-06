from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from src.cleaning import NoiseFlagger
from src.config import FEATURE_PRESETS, SEED
from src.data import check_schema
from src.features import FeatureBuilder

NoiseTreatment = Literal["all_l2", "drop_flagged", "all_huber"]
FeaturePreset = Literal["original", "final"]


def _distance_values(df: pd.DataFrame) -> np.ndarray:
    check_schema(df, ["distance"])
    distance = pd.to_numeric(df["distance"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(distance).all() or (distance <= 0).any():
        raise ValueError("distance must contain finite values greater than zero")
    return distance


def _dollar_predictions(rate_per_mile: np.ndarray, distance: np.ndarray) -> np.ndarray:
    if not np.isfinite(rate_per_mile).all():
        raise ValueError("Predicted rate per mile must be finite")
    with np.errstate(over="ignore", invalid="ignore"):
        predictions = rate_per_mile * distance
    predictions = np.clip(predictions, 1.0, np.finfo(float).max)
    if not np.isfinite(predictions).all():
        raise ValueError("Dollar predictions must be finite")
    return predictions


class BaselineModel:
    """Predict rates from fitted equipment-and-distance-bin medians."""

    def __init__(self) -> None:
        self._flagger: NoiseFlagger | None = None

    def fit(self, train_df: pd.DataFrame) -> BaselineModel:
        """Fit the baseline rate-per-mile medians on training data."""
        self._flagger = NoiseFlagger().fit(train_df)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Return positive finite dollar predictions without requiring target values."""
        if self._flagger is None:
            raise RuntimeError("BaselineModel must be fitted before calling predict")
        distance = _distance_values(df)
        expected_rate = self._flagger.expected_rate_per_mile(df).to_numpy(dtype=float)
        return _dollar_predictions(expected_rate, distance)


class LGBMRateModel:
    """LightGBM model trained to predict log rate per mile."""

    def __init__(
        self,
        noise_treatment: NoiseTreatment,
        params: dict[str, object] | None = None,
        random_state: int = SEED,
        feature_options: dict[str, object] | None = None,
        feature_preset: FeaturePreset = "original",
    ) -> None:
        if noise_treatment not in ("all_l2", "drop_flagged", "all_huber"):
            raise ValueError(
                "noise_treatment must be 'all_l2', 'drop_flagged', or 'all_huber'"
            )
        if feature_preset not in ("original", "final"):
            raise ValueError("feature_preset must be 'original' or 'final'")
        self.noise_treatment = noise_treatment
        self.params = dict(params or {})
        self.random_state = random_state
        self.feature_preset = feature_preset
        self.feature_options = dict(FEATURE_PRESETS[feature_preset])
        self.feature_options.update(feature_options or {})
        self._feature_builder: FeatureBuilder | None = None
        self._model: LGBMRegressor | None = None
        self._flagger: NoiseFlagger | None = None

    def fit(self, train_df: pd.DataFrame) -> LGBMRateModel:
        """Fit training-only features and a LightGBM model for log rate per mile."""
        check_schema(train_df, ["posted_rate", "distance"])
        distance = _distance_values(train_df)
        posted_rate = pd.to_numeric(train_df["posted_rate"], errors="raise").to_numpy(
            dtype=float
        )
        if not np.isfinite(posted_rate).all() or (posted_rate <= 0).any():
            raise ValueError("posted_rate must contain finite values greater than zero")
        log_rate_per_mile = np.log(posted_rate) - np.log(distance)

        feature_builder = FeatureBuilder(**self.feature_options).fit(train_df)
        features = feature_builder.transform(train_df)
        fit_positions = np.arange(len(train_df))
        flagger: NoiseFlagger | None = None
        if self.noise_treatment == "drop_flagged":
            flagger = NoiseFlagger().fit(train_df)
            clean_mask = flagger.clean_mask(train_df).to_numpy(dtype=bool)
            fit_positions = np.flatnonzero(clean_mask)
            if fit_positions.size == 0:
                raise ValueError("Noise treatment removed every training row")

        model_params: dict[str, object] = {
            "learning_rate": 0.05,
            "n_estimators": 600,
            "num_leaves": 31,
            "min_child_samples": 50,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "n_jobs": -1,
            "verbosity": -1,
        }
        model_params.update(self.params)
        model_params["random_state"] = self.random_state
        if self.noise_treatment == "all_huber":
            model_params["objective"] = "huber"
            model_params["alpha"] = 0.15
        else:
            model_params["objective"] = "regression"
            model_params.pop("alpha", None)

        model = LGBMRegressor(**model_params)
        model.fit(
            features.iloc[fit_positions],
            log_rate_per_mile[fit_positions],
            categorical_feature=["equipment"],
        )
        self._feature_builder = feature_builder
        self._model = model
        self._flagger = flagger
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Return positive finite dollar predictions without using posted_rate."""
        feature_builder, model = self._fitted_components()
        features = feature_builder.transform(df)
        distance = _distance_values(df)
        log_rate_per_mile = np.asarray(model.predict(features), dtype=float)
        if not np.isfinite(log_rate_per_mile).all():
            raise ValueError("LightGBM produced non-finite log rate-per-mile predictions")
        with np.errstate(over="ignore", invalid="ignore"):
            log_dollars = log_rate_per_mile + np.log(distance)
        log_dollars = np.clip(log_dollars, 0.0, np.log(np.finfo(float).max))
        predictions = np.exp(log_dollars)
        if not np.isfinite(predictions).all() or (predictions < 1.0).any():
            raise ValueError("LightGBM produced invalid dollar predictions")
        return predictions

    def feature_importance(self) -> pd.DataFrame:
        """Return LightGBM gain importance sorted from highest to lowest."""
        _, model = self._fitted_components()
        booster = model.booster_
        importance = pd.DataFrame(
            {
                "feature": booster.feature_name(),
                "gain": booster.feature_importance(importance_type="gain"),
            }
        )
        return importance.sort_values(
            ["gain", "feature"],
            ascending=[False, True],
            kind="stable",
        ).reset_index(drop=True)

    def _fitted_components(self) -> tuple[FeatureBuilder, LGBMRegressor]:
        """Return fitted preprocessing and model components."""
        if self._feature_builder is None or self._model is None:
            raise RuntimeError("LGBMRateModel must be fitted before prediction or inspection")
        return self._feature_builder, self._model
