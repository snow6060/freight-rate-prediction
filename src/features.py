from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import WEIGHT_CAP
from src.data import check_schema

_EQUIPMENT_CATEGORIES = ["Dry Van", "Flatbed", "Reefer"]
_COORDINATE_COLUMNS = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
]


def haversine_miles(
    pickup_lat: np.ndarray,
    pickup_lon: np.ndarray,
    delivery_lat: np.ndarray,
    delivery_lon: np.ndarray,
) -> np.ndarray:
    """Return vectorized great-circle distances using an Earth radius in miles."""
    coordinates = np.broadcast_arrays(
        np.asarray(pickup_lat, dtype=float),
        np.asarray(pickup_lon, dtype=float),
        np.asarray(delivery_lat, dtype=float),
        np.asarray(delivery_lon, dtype=float),
    )
    lat1, lon1, lat2, lon2 = np.deg2rad(coordinates)
    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1
    haversine = (
        np.sin(delta_lat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(delta_lon / 2) ** 2
    )
    return 2 * 3958.8 * np.arcsin(np.sqrt(np.clip(haversine, 0.0, 1.0)))


class FeatureBuilder:
    """Fit training-only imputers and build ordered model features."""

    def __init__(
        self,
        use_coordinates: bool = True,
        use_market_index: bool = True,
        use_quote_signal: bool = False,
        use_day_of_week: bool = True,
    ) -> None:
        self.use_coordinates = use_coordinates
        self.use_market_index = use_market_index
        self.use_quote_signal = use_quote_signal
        self.use_day_of_week = use_day_of_week
        self.weight_medians_by_equipment: dict[object, float] | None = None
        self.weight_global_median: float | None = None
        self.market_index_global_median: float | None = None

    def fit(self, train_df: pd.DataFrame) -> FeatureBuilder:
        """Learn imputation medians on training data only to prevent validation leakage."""
        required_columns = ["equipment", "weight"]
        if self.use_market_index:
            required_columns.append("market_index")
        check_schema(train_df, required_columns)
        self._validate_equipment(train_df["equipment"])

        weights = pd.to_numeric(train_df["weight"], errors="raise").astype(float)
        weight_values = weights.to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(weight_values).any():
            raise ValueError("weight must contain only finite values or missing values")
        absolute_weights = weights.abs()
        global_weight_median = absolute_weights.median()
        if pd.isna(global_weight_median):
            raise ValueError("Cannot fit weight imputers without non-missing training weights")
        weight_medians = (
            absolute_weights.groupby(train_df["equipment"]).median().dropna().to_dict()
        )

        global_market_median = None
        if self.use_market_index:
            market_index = pd.to_numeric(
                train_df["market_index"], errors="raise"
            ).astype(float)
            market_values = market_index.to_numpy(dtype=float, na_value=np.nan)
            if np.isinf(market_values).any():
                raise ValueError(
                    "market_index must contain only finite values or missing values"
                )
            global_market_median = market_index.median()
            if pd.isna(global_market_median):
                raise ValueError(
                    "Cannot fit market_index imputer without non-missing training values"
                )

        self.weight_medians_by_equipment = {
            equipment: float(median) for equipment, median in weight_medians.items()
        }
        self.weight_global_median = float(global_weight_median)
        self.market_index_global_median = (
            float(global_market_median) if global_market_median is not None else None
        )
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build fixed-order features; same-date market medians preserve local conditions.

        Order: weight flags/value, enabled market-index and quote features,
        distance/log_distance, equipment, enabled day_of_week, then enabled
        coordinate and haversine features.
        """
        weight_medians, global_weight_median, global_market_median = (
            self._fitted_medians()
        )
        required_columns = ["equipment", "weight", "distance", "date"]
        if self.use_market_index:
            if global_market_median is None:
                raise RuntimeError("Market-index median was not learned during fit")
            if "market_index" not in df.columns:
                raise ValueError(
                    "Missing required column 'market_index'; market-index features "
                    "are enabled"
                )
            required_columns.append("market_index")
        if self.use_quote_signal:
            required_columns.append("quote_signal")
        if self.use_coordinates:
            required_columns.extend(_COORDINATE_COLUMNS)
        check_schema(df, required_columns)
        self._validate_equipment(df["equipment"])

        dates = pd.to_datetime(df["date"], errors="raise")
        if dates.isna().any():
            raise ValueError("date must not contain missing values")
        dates = dates.dt.normalize()

        weights = pd.to_numeric(df["weight"], errors="raise").astype(float)
        weight_values = weights.to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(weight_values).any():
            raise ValueError("weight must contain only finite values or missing values")
        absolute_weights = weights.abs()
        filled_weights = absolute_weights.fillna(
            df["equipment"].map(weight_medians)
        ).fillna(global_weight_median)
        feature_data: dict[str, object] = {
            "weight_was_negative": weights.lt(0).fillna(False).to_numpy(dtype=bool),
            "weight_at_cap": absolute_weights.eq(WEIGHT_CAP)
            .fillna(False)
            .to_numpy(dtype=bool),
            "weight_missing": weights.isna().to_numpy(),
            "weight": filled_weights.to_numpy(dtype=float),
        }
        feature_columns = [
            "weight_was_negative",
            "weight_at_cap",
            "weight_missing",
            "weight",
        ]

        if self.use_market_index:
            market_index = pd.to_numeric(
                df["market_index"], errors="raise"
            ).astype(float)
            market_values = market_index.to_numpy(dtype=float, na_value=np.nan)
            if np.isinf(market_values).any():
                raise ValueError(
                    "market_index must contain only finite values or missing values"
                )
            daily_medians = (
                pd.DataFrame(
                    {"date": dates.to_numpy(), "market_index": market_values}
                )
                .groupby("date", sort=True)["market_index"]
                .median()
                .dropna()
            )
            same_date_values = dates.map(daily_medians).to_numpy(
                dtype=float, na_value=np.nan
            )
            earlier_values = np.full(len(df), np.nan, dtype=float)
            if not daily_medians.empty:
                daily_dates = pd.DatetimeIndex(daily_medians.index)
                row_dates = pd.DatetimeIndex(dates.to_numpy())
                positions = daily_dates.searchsorted(row_dates, side="left") - 1
                has_earlier_date = positions >= 0
                earlier_values[has_earlier_date] = daily_medians.to_numpy()[
                    positions[has_earlier_date]
                ]
            filled_market = market_values.copy()
            needs_fill = np.isnan(filled_market)
            fill_same_date = needs_fill & np.isfinite(same_date_values)
            filled_market[fill_same_date] = same_date_values[fill_same_date]
            needs_fill = np.isnan(filled_market)
            fill_earlier = needs_fill & np.isfinite(earlier_values)
            filled_market[fill_earlier] = earlier_values[fill_earlier]
            filled_market[np.isnan(filled_market)] = global_market_median
            feature_data["market_index_missing"] = market_index.isna().to_numpy()
            feature_data["market_index"] = filled_market
            feature_columns.extend(["market_index_missing", "market_index"])

        if self.use_quote_signal:
            quote_signal = pd.to_numeric(
                df["quote_signal"], errors="raise"
            ).to_numpy(dtype=float, na_value=np.nan)
            if not np.isfinite(quote_signal).all():
                raise ValueError("quote_signal must contain only finite non-missing values")
            feature_data["quote_signal"] = quote_signal
            feature_columns.append("quote_signal")

        distance = pd.to_numeric(df["distance"], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(distance).all() or (distance <= 0).any():
            raise ValueError("distance must contain finite values greater than zero")
        feature_data["distance"] = distance
        feature_data["log_distance"] = np.log(distance)
        feature_columns.extend(["distance", "log_distance"])
        feature_data["equipment"] = pd.Series(
            pd.Categorical(df["equipment"], categories=_EQUIPMENT_CATEGORIES),
            index=df.index,
            name="equipment",
        )
        feature_columns.append("equipment")
        if self.use_day_of_week:
            feature_data["day_of_week"] = dates.dt.dayofweek.to_numpy(dtype=np.int8)
            feature_columns.append("day_of_week")

        if self.use_coordinates:
            coordinate_values: dict[str, np.ndarray] = {}
            for column in _COORDINATE_COLUMNS:
                values = pd.to_numeric(df[column], errors="raise").to_numpy(dtype=float)
                if not np.isfinite(values).all():
                    raise ValueError(f"{column} must contain only finite values")
                coordinate_values[column] = values

            if (
                (np.abs(coordinate_values["pickup_lat"]) > 90).any()
                or (np.abs(coordinate_values["delivery_lat"]) > 90).any()
                or (np.abs(coordinate_values["pickup_lon"]) > 180).any()
                or (np.abs(coordinate_values["delivery_lon"]) > 180).any()
            ):
                raise ValueError("coordinates must be valid latitude/longitude values")

            feature_data.update(coordinate_values)
            feature_data["haversine_miles"] = haversine_miles(
                coordinate_values["pickup_lat"],
                coordinate_values["pickup_lon"],
                coordinate_values["delivery_lat"],
                coordinate_values["delivery_lon"],
            )
            feature_columns.extend(
                [*_COORDINATE_COLUMNS, "haversine_miles"]
            )

        features = pd.DataFrame(feature_data, index=df.index).loc[:, feature_columns]
        if features.isna().any().any():
            raise ValueError("Feature transformation produced missing values")
        numeric_features = features.select_dtypes(include=np.number)
        if not np.isfinite(numeric_features.to_numpy(dtype=float)).all():
            raise ValueError("Feature transformation produced non-finite values")
        return features

    @staticmethod
    def _validate_equipment(equipment: pd.Series) -> None:
        unknown = equipment.isna() | ~equipment.isin(_EQUIPMENT_CATEGORIES)
        if unknown.any():
            values = equipment.loc[unknown].drop_duplicates().tolist()
            raise ValueError(f"Unknown or missing equipment values: {values}")

    def _fitted_medians(
        self,
    ) -> tuple[dict[object, float], float, float | None]:
        """Return fitted medians or raise when fit has not completed."""
        if (
            self.weight_medians_by_equipment is None
            or self.weight_global_median is None
            or (self.use_market_index and self.market_index_global_median is None)
        ):
            raise RuntimeError("FeatureBuilder must be fitted before calling transform")
        return (
            self.weight_medians_by_equipment,
            self.weight_global_median,
            self.market_index_global_median,
        )
