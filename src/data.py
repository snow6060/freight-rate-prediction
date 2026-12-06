from collections.abc import Sequence

import pandas as pd

from src.config import DATA_DIR


def _read_data_csv(*filenames: str) -> pd.DataFrame:
    """Read the first available data file and parse its date column if present."""
    expected_paths = [DATA_DIR / filename for filename in filenames]
    path = next((candidate for candidate in expected_paths if candidate.is_file()), None)
    if path is None:
        expected = " or ".join(str(candidate) for candidate in expected_paths)
        raise FileNotFoundError(f"Expected data file at {expected}")

    df = pd.read_csv(path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    return df


def load_train() -> pd.DataFrame:
    """Load labeled training data."""
    return _read_data_csv("train_test.csv", "train-test.csv")


def load_validation() -> pd.DataFrame:
    """Load unlabeled validation data."""
    return _read_data_csv("validation.csv")


def load_december() -> pd.DataFrame:
    """Load December chart input rows."""
    return _read_data_csv("december_chart_inputs.csv", "december-chart-inputs.csv")


def load_template() -> pd.DataFrame:
    """Load the validation prediction template."""
    return _read_data_csv(
        "validation_predictions_template.csv",
        "validation-predictions-template.csv",
    )


def check_schema(df: pd.DataFrame, required_columns: Sequence[str]) -> None:
    """Raise an error listing required columns absent from a dataframe."""
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
