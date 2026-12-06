from __future__ import annotations

import argparse
from pathlib import Path
from typing import Protocol, Self

import numpy as np
import pandas as pd

from src.data import (
    check_schema,
    load_december,
    load_template,
    load_train,
    load_validation,
)
from src.models import LGBMRateModel

DECEMBER_COLUMNS = [
    "pickup",
    "delivery",
    "distance",
    "equipment",
    "weight",
    "date",
    "predicted_rate",
]
COORDINATE_COLUMNS = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]


class RateModel(Protocol):
    def fit(self, train_df: pd.DataFrame) -> Self: ...

    def predict(self, df: pd.DataFrame) -> np.ndarray: ...


def _add_training_city_coordinates(
    train: pd.DataFrame,
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Fill omitted endpoint coordinates from city medians in development data."""
    result = frame.copy()
    if all(
        column in result.columns and result[column].notna().all()
        for column in COORDINATE_COLUMNS
    ):
        return result

    check_schema(
        train,
        [
            "pickup",
            "delivery",
            "pickup_lat",
            "pickup_lon",
            "delivery_lat",
            "delivery_lon",
        ],
    )
    check_schema(frame, ["pickup", "delivery"])
    locations = pd.concat(
        [
            train[["pickup", "pickup_lat", "pickup_lon"]].rename(
                columns={
                    "pickup": "city",
                    "pickup_lat": "latitude",
                    "pickup_lon": "longitude",
                }
            ),
            train[["delivery", "delivery_lat", "delivery_lon"]].rename(
                columns={
                    "delivery": "city",
                    "delivery_lat": "latitude",
                    "delivery_lon": "longitude",
                }
            ),
        ],
        ignore_index=True,
    ).dropna(subset=["city", "latitude", "longitude"])
    city_coordinates = locations.groupby("city")[["latitude", "longitude"]].median()

    for side in ("pickup", "delivery"):
        for column, coordinate in (
            (f"{side}_lat", "latitude"),
            (f"{side}_lon", "longitude"),
        ):
            existing = (
                pd.to_numeric(result[column], errors="raise")
                if column in result.columns
                else pd.Series(np.nan, index=result.index, dtype=float)
            )
            mapped_values = result[side].map(city_coordinates[coordinate])
            result[column] = existing.fillna(mapped_values)
            if result[column].isna().any():
                missing_cities = result.loc[result[column].isna(), side].drop_duplicates()
                raise ValueError(
                    f"Cannot infer {column} from training data for cities: "
                    f"{missing_cities.tolist()}"
                )
    return result


def _validated_predictions(model: RateModel, frame: pd.DataFrame, label: str) -> np.ndarray:
    predictions = np.asarray(model.predict(frame), dtype=float)
    if predictions.ndim != 1 or len(predictions) != len(frame):
        raise ValueError(f"{label} predictions must contain one value per input row")
    if not np.isfinite(predictions).all() or (predictions <= 0).any():
        raise ValueError(f"{label} predictions must be finite and positive")
    return predictions


def build_prediction_frames(
    model: RateModel,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    template: pd.DataFrame,
    december: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create template-ordered validation predictions and completed December inputs."""
    check_schema(validation, ["load_id"])
    if list(template.columns) != ["load_id", "predicted_rate"]:
        raise ValueError("Validation template must contain load_id,predicted_rate in that order")
    if list(december.columns) != DECEMBER_COLUMNS:
        raise ValueError(
            "December inputs must contain pickup,delivery,distance,equipment,weight,date,"
            "predicted_rate in that order"
        )

    validation_ids = validation["load_id"]
    template_ids = template["load_id"]
    if validation_ids.isna().any() or validation_ids.duplicated().any():
        raise ValueError("Validation load_id values must be present and unique")
    if template_ids.isna().any() or template_ids.duplicated().any():
        raise ValueError("Template load_id values must be present and unique")

    validation_id_set = set(validation_ids.astype(str))
    template_id_set = set(template_ids.astype(str))
    if validation_id_set != template_id_set:
        raise ValueError(
            "Validation and template load_id values do not match "
            f"(missing={len(validation_id_set - template_id_set)}, "
            f"extra={len(template_id_set - validation_id_set)})"
        )

    validation_values = _validated_predictions(model, validation, "Validation")
    values_by_id = dict(zip(validation_ids.astype(str), validation_values, strict=True))
    validation_output = template.copy()
    validation_output["predicted_rate"] = (
        template_ids.astype(str).map(values_by_id).to_numpy(dtype=float)
    )

    december_features = _add_training_city_coordinates(train, december)
    december_values = _validated_predictions(model, december_features, "December")
    december_output = december.copy()
    december_output["predicted_rate"] = december_values
    return validation_output, december_output


def run_final_predictions(
    predictions_path: Path,
    december_predictions_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit the final model on all development rows and save both prediction files."""
    train = load_train()
    validation = load_validation()
    template = load_template()
    december = load_december()

    model = LGBMRateModel(
        noise_treatment="drop_flagged",
        feature_preset="final",
    ).fit(train)
    validation_output, december_output = build_prediction_frames(
        model,
        train,
        validation,
        template,
        december,
    )

    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    december_predictions_path.parent.mkdir(parents=True, exist_ok=True)
    validation_output.to_csv(predictions_path, index=False)
    december_output.to_csv(december_predictions_path, index=False)
    print(f"Wrote {len(validation_output):,} validation predictions to {predictions_path}")
    print(f"Wrote {len(december_output):,} December predictions to {december_predictions_path}")
    return validation_output, december_output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit the final freight-rate model and generate submission predictions."
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path("validation_predictions.csv"),
        help="Output CSV for load_id,predicted_rate validation predictions",
    )
    parser.add_argument(
        "--december-predictions",
        type=Path,
        default=Path("december_predictions.csv"),
        help="Output CSV for the completed December chart inputs",
    )
    args = parser.parse_args()
    run_final_predictions(args.predictions, args.december_predictions)


if __name__ == "__main__":
    main()
