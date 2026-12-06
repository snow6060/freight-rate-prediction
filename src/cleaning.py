from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    N_DISTANCE_BINS,
    NOISE_HIGH_RATIO,
    NOISE_LOW_RATIO,
    WEIGHT_CAP,
)
from src.data import check_schema


def fix_weight(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with absolute weights and flags for negative and capped values."""
    result = df.copy()
    original_weight = result["weight"]
    absolute_weight = original_weight.abs()
    result["weight_was_negative"] = original_weight.lt(0).fillna(False).astype(bool)
    result["weight_at_cap"] = absolute_weight.eq(WEIGHT_CAP).fillna(False).astype(bool)
    result["weight"] = absolute_weight
    return result


class NoiseFlagger:
    """Flag anomalous target values relative to training-set rate-per-mile medians."""

    def __init__(self) -> None:
        self._distance_edges: np.ndarray | None = None
        self._bin_medians: dict[tuple[object, object], float] | None = None
        self._equipment_medians: dict[object, float] | None = None
        self._global_median: float | None = None

    def fit(self, train_df: pd.DataFrame) -> NoiseFlagger:
        """Learn bins and medians from training data to prevent holdout leakage."""
        check_schema(train_df, ["equipment", "distance", "posted_rate"])
        distances = train_df["distance"].dropna()
        if distances.empty:
            raise ValueError("Cannot fit NoiseFlagger without non-missing training distances")

        _, edges = pd.qcut(
            distances,
            q=N_DISTANCE_BINS,
            retbins=True,
            duplicates="drop",
        )
        edges = np.asarray(edges, dtype=float)
        if len(edges) == 1:
            edges = np.array([-np.inf, np.inf])
        else:
            edges[0], edges[-1] = -np.inf, np.inf

        distance_bins = pd.cut(train_df["distance"], bins=edges, include_lowest=True)
        rate_per_mile = (train_df["posted_rate"] / train_df["distance"]).replace(
            [np.inf, -np.inf], np.nan
        )
        training_values = pd.DataFrame(
            {
                "equipment": train_df["equipment"],
                "distance_bin": distance_bins,
                "rate_per_mile": rate_per_mile,
            },
            index=train_df.index,
        )
        valid_values = training_values.dropna(subset=["equipment", "distance_bin", "rate_per_mile"])
        if valid_values.empty:
            raise ValueError("Cannot fit NoiseFlagger without finite training rate-per-mile values")

        bin_medians = valid_values.groupby(
            ["equipment", "distance_bin"], observed=True
        )["rate_per_mile"].median().to_dict()
        equipment_medians = valid_values.groupby("equipment", observed=True)[
            "rate_per_mile"
        ].median().to_dict()
        global_median = float(valid_values["rate_per_mile"].median())

        self._distance_edges = edges
        self._bin_medians = bin_medians
        self._equipment_medians = equipment_medians
        self._global_median = global_median
        return self

    def expected_rate_per_mile(self, df: pd.DataFrame) -> pd.Series:
        """Return fitted expected rate per mile for each row."""
        edges, bin_medians, equipment_medians, global_median = self._fitted_parameters()
        check_schema(df, ["equipment", "distance"])

        distance_bins = pd.cut(df["distance"], bins=edges, include_lowest=True)
        return pd.Series(
            [
                bin_medians.get(
                    (equipment, distance_bin),
                    equipment_medians.get(equipment, global_median),
                )
                for equipment, distance_bin in zip(
                    df["equipment"], distance_bins, strict=True
                )
            ],
            index=df.index,
            dtype=float,
            name="expected_rate_per_mile",
        )

    def transform(self, df: pd.DataFrame) -> pd.Series:
        """Apply fitted training bins and medians to label rows as high, low, or ok."""
        check_schema(df, ["equipment", "distance", "posted_rate"])
        expected = self.expected_rate_per_mile(df)
        rate_per_mile = df["posted_rate"] / df["distance"]
        ratio = rate_per_mile / expected
        labels = np.select(
            [ratio.gt(NOISE_HIGH_RATIO), ratio.lt(NOISE_LOW_RATIO)],
            ["high", "low"],
            default="ok",
        )
        return pd.Series(labels, index=df.index, name="noise_flag")

    def clean_mask(self, df: pd.DataFrame) -> pd.Series:
        """Return an index-aligned mask that is true for rows labeled ok."""
        return self.transform(df).eq("ok").rename("clean")

    def _fitted_parameters(
        self,
    ) -> tuple[
        np.ndarray,
        dict[tuple[object, object], float],
        dict[object, float],
        float,
    ]:
        """Return learned binning data or report that fitting is required."""
        if (
            self._distance_edges is None
            or self._bin_medians is None
            or self._equipment_medians is None
            or self._global_median is None
        ):
            raise RuntimeError("NoiseFlagger must be fitted before calling transform")
        return (
            self._distance_edges,
            self._bin_medians,
            self._equipment_medians,
            self._global_median,
        )
