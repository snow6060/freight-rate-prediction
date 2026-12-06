from __future__ import annotations

import argparse
import logging
from collections.abc import Callable, Iterable, Sequence
from typing import Protocol, Self

import numpy as np
import pandas as pd

from src.cleaning import NoiseFlagger
from src.config import OUTPUT_DIR
from src.data import load_train
from src.metrics import evaluate
from src.models import BaselineModel, LGBMRateModel
from src.split import city_holdout_folds, random_split, time_folds

logger = logging.getLogger(__name__)
METRIC_COLUMNS = [
    "all_mae",
    "all_rmse",
    "all_mape",
    "clean_mae",
    "clean_rmse",
    "clean_mape",
]
MODEL_NAMES = ("baseline", "all_l2", "drop_flagged", "all_huber")


class ModelProtocol(Protocol):
    def fit(self, train_df: pd.DataFrame) -> Self: ...

    def predict(self, df: pd.DataFrame) -> np.ndarray: ...


ModelFactory = Callable[[], ModelProtocol]
Fold = tuple[pd.Index, pd.Index]


def _evaluate_split(
    make_model: ModelFactory,
    df: pd.DataFrame,
    train_idx: pd.Index,
    test_idx: pd.Index,
) -> dict[str, float | int]:
    train_df = df.loc[train_idx]
    test_df = df.loc[test_idx]
    model = make_model().fit(train_df)
    predictions = model.predict(test_df)
    clean_mask = NoiseFlagger().fit(train_df).clean_mask(test_df).to_numpy(dtype=bool)
    metrics = evaluate(test_df["posted_rate"], predictions, clean_mask=clean_mask)
    return {column: metrics[column] for column in METRIC_COLUMNS}


def evaluate_model(
    make_model: ModelFactory,
    df: pd.DataFrame,
    folds: Sequence[Fold],
) -> pd.DataFrame:
    """Fit a fresh model and evaluate all and training-flagger-clean rows per fold."""
    rows = []
    for fold_number, (train_idx, test_idx) in enumerate(folds, start=1):
        logger.info("Evaluating fold %d (%d train, %d test)", fold_number, len(train_idx), len(test_idx))
        metrics = _evaluate_split(make_model, df, train_idx, test_idx)
        rows.append(
            {
                "fold": fold_number,
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                **metrics,
            }
        )
    return pd.DataFrame(
        rows,
        columns=["fold", "n_train", "n_test", *METRIC_COLUMNS],
    )


def _model_factory(model_name: str) -> ModelFactory:
    if model_name == "baseline":
        return BaselineModel
    if model_name in {"all_l2", "drop_flagged", "all_huber"}:
        return lambda: LGBMRateModel(noise_treatment=model_name)
    raise ValueError(f"Unknown model name: {model_name}")


def _write_results(results: pd.DataFrame, filename: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_DIR / filename, index=False)
    logger.info("Wrote results to %s", OUTPUT_DIR / filename)


def run_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Evaluate the baseline and all LightGBM treatments on configured time folds."""
    folds = time_folds(df)
    result_frames = []
    for model_name in MODEL_NAMES:
        logger.info("Running time-fold matrix for %s", model_name)
        results = evaluate_model(_model_factory(model_name), df, folds)
        results.insert(0, "model", model_name)
        result_frames.append(results)
    matrix = pd.concat(result_frames, ignore_index=True)
    _write_results(matrix, "cv_results.csv")

    summary_rows = []
    for model_name, model_results in matrix.groupby("model", sort=False):
        final_fold = model_results.loc[model_results["fold"].eq(3)]
        if final_fold.empty:
            raise ValueError("The time-fold matrix does not contain fold 3")
        summary_rows.append(
            {
                "model": model_name,
                "fold-3 clean_mae": final_fold["clean_mae"].iloc[0],
                "fold-3 clean_mape": final_fold["clean_mape"].iloc[0],
                "mean clean_mae across folds": model_results["clean_mae"].mean(),
                "mean all_mae across folds": model_results["all_mae"].mean(),
                "mean all_rmse across folds": model_results["all_rmse"].mean(),
            }
        )
    print(pd.DataFrame(summary_rows).to_string(index=False))
    return matrix


def city_holdout_check(
    df: pd.DataFrame,
    model_factory: ModelFactory,
    seeds: Iterable[int] = range(5),
) -> pd.DataFrame:
    """Evaluate seeded city holdouts and report per-seed and mean metrics."""
    rows = []
    for seed in seeds:
        logger.info("Evaluating city holdout seed %s", seed)
        train_idx, test_idx, held_out, affected_percent = city_holdout_folds(
            df,
            seed=seed,
        )
        metrics = _evaluate_split(model_factory, df, train_idx, test_idx)
        rows.append(
            {
                "seed": seed,
                "held_out_cities": ", ".join(map(str, held_out)),
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                "affected_percent": affected_percent,
                **metrics,
            }
        )
    if not rows:
        raise ValueError("At least one seed is required")
    results = pd.DataFrame(rows)
    _write_results(results, "city_holdout_results.csv")
    print("City holdout results by seed:")
    print(results.to_string(index=False))
    print("Average across seeds:")
    print(results[["affected_percent", *METRIC_COLUMNS]].mean().to_frame("mean").T.to_string())
    return results


def leakage_demo(df: pd.DataFrame, model_factory: ModelFactory) -> pd.DataFrame:
    """Compare clean-row MAE for a random split and the final chronological fold."""
    random_indices = random_split(df)
    final_time_fold = time_folds(df)[-1]
    rows = []
    for split_name, (train_idx, test_idx) in (
        ("random", random_indices),
        ("last_time_fold", final_time_fold),
    ):
        logger.info("Evaluating leakage demonstration split: %s", split_name)
        metrics = _evaluate_split(model_factory, df, train_idx, test_idx)
        rows.append({"split": split_name, "clean_mae": metrics["clean_mae"]})
    results = pd.DataFrame(rows)
    print(results.to_string(index=False))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run freight-rate model validation.")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--matrix", action="store_true", help="Run the time-fold model matrix.")
    modes.add_argument("--cities", choices=MODEL_NAMES, help="Run seeded city holdout validation.")
    modes.add_argument("--leakage", choices=MODEL_NAMES, help="Compare random and time splits.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    train_df = load_train()
    if args.matrix:
        run_matrix(train_df)
    elif args.cities:
        city_holdout_check(train_df, _model_factory(args.cities))
    else:
        leakage_demo(train_df, _model_factory(args.leakage))


if __name__ == "__main__":
    main()
