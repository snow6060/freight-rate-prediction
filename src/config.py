from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
OUTPUT_DIR = REPO_ROOT / "outputs"
REPORT_DIR = REPO_ROOT / "reports"

SEED = 42
WEIGHT_CAP = 47_500
NOISE_HIGH_RATIO = 2.0
NOISE_LOW_RATIO = 0.6
N_DISTANCE_BINS = 20
TRAILING_RATE_WINDOW_DAYS = 90

DECEMBER_FIXED_INPUTS = {
    "pickup": "Lexington",
    "delivery": "Fort Wayne",
    "distance": 360,
    "equipment": "Dry Van",
    "weight": 32_000,
}

FOLD_CUTOFFS = ["2025-04-30", "2025-06-30", "2025-08-31"]

FEATURE_PRESETS = {
    "original": {
        "use_market_index": True,
        "use_quote_signal": False,
        "use_coordinates": True,
        "use_day_of_week": True,
    },
    "final": {
        "use_market_index": False,
        "use_quote_signal": False,
        "use_coordinates": True,
        "use_day_of_week": True,
    },
}
