import numpy as np
import pandas as pd
import pytest

from src.features import FeatureBuilder, haversine_miles


def _training_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "equipment": ["Dry Van", "Dry Van", "Flatbed"],
            "weight": [-100.0, 300.0, 500.0],
            "market_index": [10.0, 20.0, 30.0],
        }
    )


def _transform_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "load_id": range(8),
            "pickup": ["A"] * 8,
            "delivery": ["B"] * 8,
            "pickup_lat": [0.0] * 8,
            "pickup_lon": [0.0] * 8,
            "delivery_lat": [0.0] * 8,
            "delivery_lon": [1.0] * 8,
            "distance": [100.0] * 8,
            "equipment": [
                "Dry Van",
                "Dry Van",
                "Dry Van",
                "Dry Van",
                "Flatbed",
                "Dry Van",
                "Dry Van",
                "Dry Van",
            ],
            "weight": [
                np.nan,
                47_500.0,
                -30_000.0,
                -47_500.0,
                np.nan,
                np.nan,
                200.0,
                300.0,
            ],
            "date": [
                "2025-01-02",
                "2024-12-30",
                "2025-01-01",
                "2025-01-01",
                "2025-01-01",
                "2025-01-03",
                "2025-01-03",
                "2025-01-04",
            ],
            "market_index": [np.nan, np.nan, 10.0, 14.0, np.nan, 30.0, np.nan, np.nan],
            "quote_signal": range(8),
            "posted_rate": [1_000.0] * 8,
        }
    )


def test_fit_stores_only_training_medians_without_target():
    builder = FeatureBuilder(use_coordinates=False).fit(_training_frame())

    assert builder.weight_medians_by_equipment == {"Dry Van": 200.0, "Flatbed": 500.0}
    assert builder.weight_global_median == 300.0
    assert builder.market_index_global_median == 20.0


def test_transform_imputes_and_returns_ordered_features_without_mutating_input():
    frame = _transform_frame()
    original = frame.copy(deep=True)
    builder = FeatureBuilder().fit(_training_frame())

    features = builder.transform(frame)

    assert features.columns.tolist() == [
        "weight_was_negative",
        "weight_at_cap",
        "weight_missing",
        "weight",
        "market_index_missing",
        "market_index",
        "distance",
        "log_distance",
        "equipment",
        "day_of_week",
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "haversine_miles",
    ]
    assert features.index.equals(frame.index)
    assert not features.isna().any().any()
    assert features["weight"].tolist() == [
        200.0,
        47_500.0,
        30_000.0,
        47_500.0,
        500.0,
        200.0,
        200.0,
        300.0,
    ]
    assert features["weight_was_negative"].tolist() == [
        False,
        False,
        True,
        True,
        False,
        False,
        False,
        False,
    ]
    assert features["weight_at_cap"].tolist() == [
        False,
        True,
        False,
        True,
        False,
        False,
        False,
        False,
    ]
    assert features["weight_missing"].tolist() == [
        True,
        False,
        False,
        False,
        True,
        True,
        False,
        False,
    ]
    assert features["market_index"].tolist() == [
        12.0,
        20.0,
        10.0,
        14.0,
        12.0,
        30.0,
        30.0,
        30.0,
    ]
    assert features["market_index_missing"].tolist() == [
        True,
        True,
        False,
        False,
        True,
        False,
        True,
        True,
    ]
    assert features["equipment"].cat.categories.tolist() == [
        "Dry Van",
        "Flatbed",
        "Reefer",
    ]
    assert features["haversine_miles"].eq(features["haversine_miles"].iloc[0]).all()
    assert "posted_rate" not in features
    assert "load_id" not in features
    assert "date" not in features
    assert "quote_signal" not in features
    assert "pickup" not in features
    assert "delivery" not in features
    pd.testing.assert_frame_equal(frame, original)


def test_transform_without_coordinates_omits_coordinate_features():
    frame = _transform_frame().drop(columns=[
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
    ])
    features = FeatureBuilder(use_coordinates=False).fit(_training_frame()).transform(
        frame
    )

    assert features.columns.tolist() == [
        "weight_was_negative",
        "weight_at_cap",
        "weight_missing",
        "weight",
        "market_index_missing",
        "market_index",
        "distance",
        "log_distance",
        "equipment",
        "day_of_week",
    ]


def test_feature_options_add_quote_and_omit_disabled_features():
    training = _training_frame().drop(columns="market_index")
    frame = _transform_frame().drop(
        columns=[
            "market_index",
            "pickup_lat",
            "pickup_lon",
            "delivery_lat",
            "delivery_lon",
        ]
    )
    features = FeatureBuilder(
        use_coordinates=False,
        use_market_index=False,
        use_quote_signal=True,
        use_day_of_week=False,
    ).fit(training).transform(frame)

    assert features.columns.tolist() == [
        "weight_was_negative",
        "weight_at_cap",
        "weight_missing",
        "weight",
        "quote_signal",
        "distance",
        "log_distance",
        "equipment",
    ]
    assert features["quote_signal"].tolist() == list(range(8))
    assert "market_index" not in features
    assert "market_index_missing" not in features
    assert "day_of_week" not in features
    assert "haversine_miles" not in features


def test_quote_signal_must_be_present_and_finite():
    frame = _transform_frame()
    frame.loc[0, "quote_signal"] = np.nan

    with pytest.raises(ValueError, match="quote_signal"):
        FeatureBuilder(use_quote_signal=True).fit(_training_frame()).transform(frame)


def test_trailing_rate_feature_uses_only_prior_dates_and_falls_back_in_order():
    train = pd.DataFrame(
        {
            "equipment": ["Dry Van"] * 3,
            "weight": [30_000.0] * 3,
            "date": pd.to_datetime(
                ["2025-01-01", "2025-01-02", "2025-01-03"]
            ),
            "distance": [100.0] * 3,
            "posted_rate": [200.0, 400.0, 600.0],
        }
    )
    builder = FeatureBuilder(
        use_coordinates=False,
        use_market_index=False,
        use_day_of_week=False,
        use_trailing_rate=True,
    ).fit(train)

    training_features = builder.transform(train)
    queries = pd.DataFrame(
        {
            "equipment": ["Dry Van", "Dry Van"],
            "weight": [30_000.0] * 2,
            "date": pd.to_datetime(["2025-01-02", "2025-01-04"]),
            "distance": [100.0] * 2,
        },
        index=[7, 7],
    )
    query_features = builder.transform(queries)

    assert training_features["trailing_rate_missing"].tolist() == [True, False, False]
    np.testing.assert_allclose(
        training_features["trailing_log_rate_per_mile"].iloc[1:],
        np.log([2.0, 3.0]),
    )
    np.testing.assert_allclose(
        query_features["trailing_log_rate_per_mile"], np.log([2.0, 4.0])
    )
    assert not query_features["trailing_rate_missing"].any()
    assert query_features.index.tolist() == [7, 7]


def test_transform_requires_market_index_and_known_equipment():
    builder = FeatureBuilder(use_coordinates=False).fit(_training_frame())
    frame = _transform_frame().drop(columns=["market_index"])
    with pytest.raises(ValueError, match="market_index"):
        builder.transform(frame)

    frame = _transform_frame().drop(
        columns=["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
    )
    frame.loc[0, "equipment"] = "Unknown"
    with pytest.raises(ValueError, match="Unknown or missing equipment"):
        FeatureBuilder(use_coordinates=False).fit(_training_frame()).transform(frame)


def test_haversine_miles_is_vectorized():
    distances = haversine_miles(
        np.array([0.0, 0.0]),
        np.array([0.0, 0.0]),
        np.array([0.0, 1.0]),
        np.array([1.0, 0.0]),
    )

    assert distances.shape == (2,)
    assert distances[0] == pytest.approx(69.09, abs=0.1)
    assert distances[1] == pytest.approx(69.09, abs=0.1)
