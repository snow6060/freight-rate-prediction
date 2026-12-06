import numpy as np
import pandas as pd

from src.cleaning import NoiseFlagger, fix_weight


def _noise_training_frame() -> pd.DataFrame:
    rate_per_mile = np.full(100, 2.0)
    rate_per_mile[-2:] = [8.0, 0.4]
    distance = np.full(100, 100.0)
    return pd.DataFrame(
        {
            "equipment": ["Dry Van"] * 100,
            "distance": distance,
            "posted_rate": rate_per_mile * distance,
        }
    )


def test_fix_weight_flags_values_without_mutating_input():
    frame = pd.DataFrame(
        {"weight": [-30_000.0, np.nan, 47_500.0, -47_500.0, 12_000.0]}
    )
    original = frame.copy(deep=True)

    result = fix_weight(frame)

    assert result["weight"].iloc[0] == 30_000
    assert pd.isna(result["weight"].iloc[1])
    assert result["weight_was_negative"].tolist() == [
        True,
        False,
        False,
        True,
        False,
    ]
    assert result["weight_at_cap"].tolist() == [
        False,
        False,
        True,
        True,
        False,
    ]
    assert len(result) == len(frame)
    pd.testing.assert_frame_equal(frame, original)


def test_noise_flagger_identifies_two_corrupted_training_rows():
    frame = _noise_training_frame()
    flagger = NoiseFlagger().fit(frame)

    flags = flagger.transform(frame)

    assert flags.value_counts().to_dict() == {"ok": 98, "high": 1, "low": 1}
    assert flags.iloc[-2:].tolist() == ["high", "low"]


def test_noise_flagger_handles_distances_outside_training_range():
    frame = _noise_training_frame()
    flagger = NoiseFlagger().fit(frame)
    unseen = pd.DataFrame(
        {
            "equipment": ["Dry Van", "Dry Van"],
            "distance": [50.0, 200.0],
            "posted_rate": [100.0, 400.0],
        }
    )

    flags = flagger.transform(unseen)

    assert flags.tolist() == ["ok", "ok"]


def test_expected_rate_per_mile_uses_fitted_medians_and_preserves_index():
    frame = _noise_training_frame()
    frame.index = range(100, 200)
    flagger = NoiseFlagger().fit(frame)

    expected = flagger.expected_rate_per_mile(frame)

    assert expected.index.equals(frame.index)
    assert expected.name == "expected_rate_per_mile"
    assert expected.eq(2.0).all()


def test_expected_rate_per_mile_uses_equipment_fallback_for_empty_bin():
    distances = np.arange(1.0, 101.0)
    training = pd.DataFrame(
        {
            "equipment": ["Dry Van"] * len(distances) + ["Reefer"],
            "distance": np.append(distances, 1.0),
            "posted_rate": np.append(distances * 2.0, 3.0),
        }
    )
    flagger = NoiseFlagger().fit(training)
    query = pd.DataFrame({"equipment": ["Reefer"], "distance": [100.0]})

    expected = flagger.expected_rate_per_mile(query)

    assert expected.tolist() == [3.0]


def test_transform_does_not_change_fitted_state():
    flagger = NoiseFlagger().fit(_noise_training_frame())
    edges_before = flagger._distance_edges.copy()
    bins_before = flagger._bin_medians.copy()
    equipment_before = flagger._equipment_medians.copy()
    global_before = flagger._global_median
    frame_b = pd.DataFrame(
        {
            "equipment": ["Dry Van"],
            "distance": [100.0],
            "posted_rate": [800.0],
        }
    )

    flagger.transform(frame_b)

    np.testing.assert_array_equal(flagger._distance_edges, edges_before)
    assert flagger._bin_medians == bins_before
    assert flagger._equipment_medians == equipment_before
    assert flagger._global_median == global_before


def test_clean_mask_is_true_exactly_for_ok_flags():
    frame = _noise_training_frame()
    flagger = NoiseFlagger().fit(frame)

    flags = flagger.transform(frame)
    clean = flagger.clean_mask(frame)

    assert clean.tolist() == flags.eq("ok").tolist()
