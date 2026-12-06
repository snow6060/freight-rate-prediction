import pandas as pd

from src.split import city_holdout_folds, random_split, time_folds


def _daily_frame() -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", "2025-10-31", freq="D")
    lanes = [("A", "B"), ("B", "C"), ("C", "D"), ("D", "A")]
    return pd.DataFrame(
        [
            {"date": date, "pickup": pickup, "delivery": delivery}
            for date in dates
            for pickup, delivery in lanes
        ]
    )


def test_time_folds_have_ordered_non_overlapping_two_month_windows():
    frame = _daily_frame()

    folds = time_folds(frame)

    assert len(folds) == 3
    for train_idx, test_idx in folds:
        train_dates = frame.loc[train_idx, "date"]
        test_dates = frame.loc[test_idx, "date"]
        assert train_dates.max() < test_dates.min()
        assert train_idx.intersection(test_idx).empty
        assert test_dates.dt.normalize().nunique() in {61, 62}


def test_city_holdout_excludes_held_out_cities_from_train():
    frame = _daily_frame()

    train_idx, test_idx, held_out_cities, _ = city_holdout_folds(
        frame,
        n_cities=2,
        seed=17,
    )
    repeated = city_holdout_folds(frame, n_cities=2, seed=17)

    train_rows = frame.loc[train_idx]
    test_rows = frame.loc[test_idx]
    assert not train_rows["pickup"].isin(held_out_cities).any()
    assert not train_rows["delivery"].isin(held_out_cities).any()
    assert (
        test_rows["pickup"].isin(held_out_cities)
        | test_rows["delivery"].isin(held_out_cities)
    ).all()
    assert held_out_cities == repeated[2]


def test_random_split_is_disjoint_and_uses_requested_fraction():
    frame = pd.DataFrame({"value": range(100)})

    train_idx, test_idx = random_split(frame, test_size=0.2, seed=17)

    assert train_idx.intersection(test_idx).empty
    assert len(test_idx) / len(frame) == 0.2
    assert "must not be used for model selection" in random_split.__doc__
