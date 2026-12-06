import numpy as np
import pytest

from src.metrics import evaluate, mae, mape, rmse


@pytest.mark.parametrize("metric", [mae, rmse, mape])
def test_metric_rejects_mismatched_lengths(metric):
    with pytest.raises(ValueError, match="same length"):
        metric([100, 200], [100])


@pytest.mark.parametrize("metric", [mae, rmse, mape])
def test_metric_rejects_non_finite_predictions(metric):
    with pytest.raises(ValueError, match="y_pred"):
        metric([100, 200], [100, np.inf])


def test_metrics_are_calculated_in_dollars_and_percent():
    actual = [100, 200, 400]
    predicted = [110, 180, 360]

    assert mae(actual, predicted) == pytest.approx(70 / 3)
    assert rmse(actual, predicted) == pytest.approx(np.sqrt(700))
    assert mape(actual, predicted) == pytest.approx(10)


def test_evaluate_reports_all_and_clean_metrics():
    result = evaluate(
        [100, 200, 400],
        [110, 180, 360],
        clean_mask=[True, False, True],
    )

    assert result == {
        "all_mae": pytest.approx(70 / 3),
        "all_rmse": pytest.approx(np.sqrt(700)),
        "all_mape": pytest.approx(10),
        "n_all": 3,
        "clean_mae": pytest.approx(25),
        "clean_rmse": pytest.approx(np.sqrt(850)),
        "clean_mape": pytest.approx(10),
        "n_clean": 2,
    }


def test_evaluate_includes_counts_without_clean_metrics():
    result = evaluate([100, 200], [110, 180])

    assert result["n_all"] == 2
    assert result["n_clean"] is None
    assert "clean_mae" not in result


def test_evaluate_rejects_clean_mask_length_mismatch():
    with pytest.raises(ValueError, match="clean_mask"):
        evaluate([100, 200], [100, 200], clean_mask=[True])


def test_mape_rejects_zero_actual_values():
    with pytest.raises(ValueError, match="zero"):
        mape([0, 100], [10, 110])
