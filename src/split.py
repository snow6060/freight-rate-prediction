from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.config import FOLD_CUTOFFS, SEED
from src.data import check_schema


def _window_end(cutoff: pd.Timestamp) -> pd.Timestamp:
    """Return the last calendar day two months after the cutoff month."""
    two_months_later = cutoff + pd.DateOffset(months=2)
    return two_months_later.to_period("M").end_time.normalize()


def time_folds(
    df: pd.DataFrame,
    cutoffs: Sequence[str] = FOLD_CUTOFFS,
) -> list[tuple[pd.Index, pd.Index]]:
    """Create expanding time folds with a two-calendar-month test window."""
    check_schema(df, ["date"])
    dates = pd.to_datetime(df["date"])
    folds: list[tuple[pd.Index, pd.Index]] = []

    for cutoff_value in cutoffs:
        cutoff = pd.Timestamp(cutoff_value)
        window_end = _window_end(cutoff)
        train_mask = dates.le(cutoff)
        test_mask = dates.gt(cutoff) & dates.le(window_end)
        train_idx = df.index[train_mask.to_numpy()]
        test_idx = df.index[test_mask.to_numpy()]

        if train_mask.sum() == 0 or test_mask.sum() == 0:
            raise ValueError(f"Cutoff {cutoff.date()} produces an empty train or test fold")
        assert dates.loc[train_mask].max() < dates.loc[test_mask].min()
        assert train_idx.intersection(test_idx).empty
        folds.append((train_idx, test_idx))

    return folds


def city_holdout_folds(
    df: pd.DataFrame,
    cutoff: str = "2025-08-31",
    n_cities: int = 4,
    seed: int = SEED,
) -> tuple[pd.Index, pd.Index, list[object], float]:
    """Hold out seeded cities in a future window and report its affected share."""
    check_schema(df, ["date", "pickup", "delivery"])
    if n_cities < 0:
        raise ValueError("n_cities must be non-negative")

    cities = sorted(
        set(df["pickup"].dropna()).union(df["delivery"].dropna()),
        key=str,
    )
    if n_cities > len(cities):
        raise ValueError(
            f"n_cities ({n_cities}) exceeds the number of available cities ({len(cities)})"
        )

    rng = np.random.default_rng(seed)
    held_out_cities = list(
        rng.choice(np.asarray(cities, dtype=object), size=n_cities, replace=False)
    )
    dates = pd.to_datetime(df["date"])
    cutoff_date = pd.Timestamp(cutoff)
    window_end = _window_end(cutoff_date)
    in_test_window = dates.gt(cutoff_date) & dates.le(window_end)
    involves_held_out_city = df["pickup"].isin(held_out_cities) | df[
        "delivery"
    ].isin(held_out_cities)

    train_mask = dates.le(cutoff_date) & ~involves_held_out_city
    test_mask = in_test_window & involves_held_out_city
    train_idx = df.index[train_mask.to_numpy()]
    test_idx = df.index[test_mask.to_numpy()]
    window_size = int(in_test_window.sum())
    affected_percent = (
        float(test_mask.sum() / window_size * 100) if window_size else 0.0
    )

    return train_idx, test_idx, held_out_cities, affected_percent


def random_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = SEED,
) -> tuple[pd.Index, pd.Index]:
    """Create a seeded demonstration split.

    It must not be used for model selection because rows from the same dates
    leak across the split.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size must be greater than 0 and less than 1")
    if len(df) < 2:
        raise ValueError("At least two rows are required for a random split")

    n_test = int(np.ceil(len(df) * test_size))
    if n_test >= len(df):
        raise ValueError("test_size leaves no rows for the training split")

    positions = np.random.default_rng(seed).permutation(len(df))
    test_idx = df.index.take(positions[:n_test])
    train_idx = df.index.take(positions[n_test:])
    return train_idx, test_idx
