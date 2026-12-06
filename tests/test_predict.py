import numpy as np
import pandas as pd
import pytest

from src.predict import build_prediction_frames


class _SequenceModel:
    def __init__(self, predictions):
        self.predictions = iter(predictions)

    def predict(self, frame):
        return np.asarray(next(self.predictions)[: len(frame)])


def _december_frame():
    return pd.DataFrame(
        {
            "pickup": ["Lexington", "Lexington"],
            "delivery": ["Fort Wayne", "Fort Wayne"],
            "distance": [360.0, 360.0],
            "equipment": ["Dry Van", "Dry Van"],
            "weight": [32_000.0, 32_000.0],
            "date": pd.to_datetime(["2025-12-01", "2025-12-02"]),
            "predicted_rate": [np.nan, np.nan],
        }
    )


def _training_locations():
    return pd.DataFrame(
        {
            "pickup": ["Lexington"],
            "delivery": ["Fort Wayne"],
            "pickup_lat": [36.99],
            "pickup_lon": [-84.99],
            "delivery_lat": [41.31],
            "delivery_lon": [-85.36],
        }
    )


def test_build_prediction_frames_aligns_to_template_and_preserves_december_inputs():
    validation = pd.DataFrame(
        {
            "load_id": ["TE-000002", "TE-000001"],
            "distance": [200.0, 100.0],
        }
    )
    template = pd.DataFrame(
        {
            "load_id": ["TE-000001", "TE-000002"],
            "predicted_rate": [np.nan, np.nan],
        }
    )
    december = _december_frame()

    validation_output, december_output = build_prediction_frames(
        _SequenceModel([[220.0, 110.0], [300.0, 310.0]]),
        _training_locations(),
        validation,
        template,
        december,
    )

    assert validation_output["load_id"].tolist() == ["TE-000001", "TE-000002"]
    assert validation_output["predicted_rate"].tolist() == [110.0, 220.0]
    assert december_output.columns.tolist() == december.columns.tolist()
    assert december_output["predicted_rate"].tolist() == [300.0, 310.0]
    pd.testing.assert_frame_equal(
        december_output.drop(columns="predicted_rate"),
        december.drop(columns="predicted_rate"),
    )


def test_build_prediction_frames_rejects_mismatched_template_ids():
    validation = pd.DataFrame({"load_id": ["TE-000001"], "distance": [100.0]})
    template = pd.DataFrame(
        {"load_id": ["TE-000002"], "predicted_rate": [np.nan]}
    )

    with pytest.raises(ValueError, match="load_id values do not match"):
        build_prediction_frames(
            _SequenceModel([[100.0]]),
            _training_locations(),
            validation,
            template,
            _december_frame(),
        )


def test_build_prediction_frames_rejects_nonpositive_predictions():
    validation = pd.DataFrame({"load_id": ["TE-000001"], "distance": [100.0]})
    template = pd.DataFrame(
        {"load_id": ["TE-000001"], "predicted_rate": [np.nan]}
    )

    with pytest.raises(ValueError, match="finite and positive"):
        build_prediction_frames(
            _SequenceModel([[0.0]]),
            _training_locations(),
            validation,
            template,
            _december_frame(),
        )


def test_build_prediction_frames_requires_training_coordinates_for_unknown_city():
    december = _december_frame()
    december.loc[0, "pickup"] = "Unknown city"

    with pytest.raises(ValueError, match="Cannot infer pickup_lat"):
        build_prediction_frames(
            _SequenceModel([[100.0], [200.0, 210.0]]),
            _training_locations(),
            pd.DataFrame({"load_id": ["TE-000001"], "distance": [100.0]}),
            pd.DataFrame({"load_id": ["TE-000001"], "predicted_rate": [np.nan]}),
            december,
        )
