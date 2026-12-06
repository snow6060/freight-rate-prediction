from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def _validated_arrays(
    y_true: ArrayLike,
    y_pred: ArrayLike,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert metric inputs to finite, matching one-dimensional arrays."""
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError("y_true and y_pred must be one-dimensional")
    if len(actual) != len(predicted):
        raise ValueError("y_true and y_pred must have the same length")
    if not np.isfinite(predicted).all():
        raise ValueError("y_pred must contain only finite values")
    if not np.isfinite(actual).all():
        raise ValueError("y_true must contain only finite values")
    if len(actual) == 0:
        raise ValueError("Metrics require at least one observation")
    return actual, predicted


def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Return mean absolute error in dollars."""
    actual, predicted = _validated_arrays(y_true, y_pred)
    return float(np.mean(np.abs(actual - predicted)))


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Return root mean squared error in dollars."""
    actual, predicted = _validated_arrays(y_true, y_pred)
    return float(np.sqrt(np.mean(np.square(actual - predicted))))


def mape(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Return mean absolute percentage error as a percentage."""
    actual, predicted = _validated_arrays(y_true, y_pred)
    if np.equal(actual, 0).any():
        raise ValueError("MAPE is undefined when y_true contains zero")
    return float(np.mean(np.abs((actual - predicted) / actual)) * 100)


def evaluate(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    clean_mask: ArrayLike | None = None,
) -> dict[str, float | int | None]:
    """Return dollar-scale metrics for all rows and optionally clean rows."""
    actual, predicted = _validated_arrays(y_true, y_pred)
    results: dict[str, float | int | None] = {
        "all_mae": mae(actual, predicted),
        "all_rmse": rmse(actual, predicted),
        "all_mape": mape(actual, predicted),
        "n_all": len(actual),
        "n_clean": None,
    }

    if clean_mask is not None:
        mask = np.asarray(clean_mask)
        if mask.ndim != 1 or len(mask) != len(actual):
            raise ValueError("clean_mask must have the same length as y_true")
        if not np.issubdtype(mask.dtype, np.bool_):
            raise ValueError("clean_mask must contain boolean values")
        n_clean = int(mask.sum())
        if n_clean == 0:
            raise ValueError("clean_mask selects no rows; clean metrics are undefined")
        clean_actual = actual[mask]
        clean_predicted = predicted[mask]
        results.update(
            {
                "clean_mae": mae(clean_actual, clean_predicted),
                "clean_rmse": rmse(clean_actual, clean_predicted),
                "clean_mape": mape(clean_actual, clean_predicted),
                "n_clean": n_clean,
            }
        )

    return results
