from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.config import OUTPUT_DIR, SEED

logger = logging.getLogger(__name__)
_EXCLUDED_COLUMNS = {"load_id", "posted_rate"}
_REPORT_COLUMNS = [
    "feature",
    "kind",
    "train_missing_pct",
    "validation_missing_pct",
    "train_unique",
    "validation_unique",
    "train_mean",
    "validation_mean",
    "train_median",
    "validation_median",
    "train_std",
    "validation_std",
    "train_daily_mean_std",
    "validation_daily_mean_std",
    "standardized_mean_diff",
    "ks_statistic",
    "categorical_tv",
    "validation_unseen_pct",
    "train_min",
    "train_max",
    "validation_min",
    "validation_max",
]


def _numeric_values(series: pd.Series, feature: str) -> pd.Series:
    if feature == "date":
        dates = pd.to_datetime(series, errors="coerce")
        return dates.astype("int64").where(dates.notna(), np.nan) / 86_400_000_000_000
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def _daily_mean_std(df: pd.DataFrame, feature: str) -> float:
    if feature == "date" or "date" not in df.columns:
        return np.nan
    dates = pd.to_datetime(df["date"], errors="coerce")
    values = _numeric_values(df[feature], feature)
    daily_means = pd.DataFrame({"date": dates, "value": values}).groupby("date")[
        "value"
    ].mean()
    return float(daily_means.std())


def feature_shift_report(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compare every shared input feature, excluding target and row identifier."""
    features = [
        column
        for column in train_df.columns
        if column in validation_df.columns and column not in _EXCLUDED_COLUMNS
    ]
    rows = []
    for feature in features:
        train_values, validation_values = train_df[feature], validation_df[feature]
        row = {
            "feature": feature,
            "kind": "numeric",
            "train_missing_pct": float(train_values.isna().mean() * 100),
            "validation_missing_pct": float(validation_values.isna().mean() * 100),
            "train_unique": int(train_values.nunique()),
            "validation_unique": int(validation_values.nunique()),
        }
        is_numeric = feature == "date" or pd.api.types.is_numeric_dtype(train_values)
        if is_numeric:
            train_numeric = _numeric_values(train_values, feature).dropna()
            validation_numeric = _numeric_values(validation_values, feature).dropna()
            train_std, validation_std = train_numeric.std(), validation_numeric.std()
            pooled_std = np.sqrt((train_std**2 + validation_std**2) / 2)
            row.update(
                {
                    "train_mean": train_numeric.mean(),
                    "validation_mean": validation_numeric.mean(),
                    "train_median": train_numeric.median(),
                    "validation_median": validation_numeric.median(),
                    "train_std": train_std,
                    "validation_std": validation_std,
                    "train_daily_mean_std": _daily_mean_std(train_df, feature),
                    "validation_daily_mean_std": _daily_mean_std(
                        validation_df, feature
                    ),
                    "standardized_mean_diff": (
                        (validation_numeric.mean() - train_numeric.mean()) / pooled_std
                        if pooled_std and np.isfinite(pooled_std)
                        else 0.0
                    ),
                    "ks_statistic": (
                        ks_2samp(train_numeric, validation_numeric).statistic
                        if len(train_numeric) and len(validation_numeric)
                        else np.nan
                    ),
                    "categorical_tv": np.nan,
                    "validation_unseen_pct": np.nan,
                    "train_min": train_values.min(),
                    "train_max": train_values.max(),
                    "validation_min": validation_values.min(),
                    "validation_max": validation_values.max(),
                }
            )
        else:
            train_categories = train_values.dropna().astype(str).value_counts(normalize=True)
            validation_categories = (
                validation_values.dropna().astype(str).value_counts(normalize=True)
            )
            category_union = train_categories.index.union(validation_categories.index)
            total_variation = (
                train_categories.reindex(category_union, fill_value=0)
                .sub(validation_categories.reindex(category_union, fill_value=0))
                .abs()
                .sum()
                / 2
            )
            nonmissing_validation = validation_values.dropna().astype(str)
            row.update(
                {
                    "kind": "categorical",
                    "train_mean": np.nan,
                    "validation_mean": np.nan,
                    "train_median": np.nan,
                    "validation_median": np.nan,
                    "train_std": np.nan,
                    "validation_std": np.nan,
                    "train_daily_mean_std": np.nan,
                    "validation_daily_mean_std": np.nan,
                    "standardized_mean_diff": np.nan,
                    "ks_statistic": np.nan,
                    "categorical_tv": float(total_variation),
                    "validation_unseen_pct": float(
                        (~nonmissing_validation.isin(train_categories.index)).mean() * 100
                    )
                    if len(nonmissing_validation)
                    else 0.0,
                    "train_min": np.nan,
                    "train_max": np.nan,
                    "validation_min": np.nan,
                    "validation_max": np.nan,
                }
            )
        rows.append(row)
    return pd.DataFrame(rows, columns=_REPORT_COLUMNS)


def adversarial_validation_auc(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
) -> float:
    """Estimate train/validation separability, excluding date, ID, and target."""
    features = [
        column
        for column in train_df.columns
        if column in validation_df.columns
        and column not in _EXCLUDED_COLUMNS
        and column != "date"
    ]
    if not features:
        raise ValueError("No shared input features are available for adversarial validation")

    combined = pd.concat(
        [train_df[features], validation_df[features]],
        ignore_index=True,
    )
    labels = np.concatenate(
        [np.zeros(len(train_df), dtype=np.int8), np.ones(len(validation_df), dtype=np.int8)]
    )
    categorical = [
        column
        for column in features
        if not pd.api.types.is_numeric_dtype(combined[column])
    ]
    numeric = [column for column in features if column not in categorical]
    for column in categorical:
        combined[column] = combined[column].astype("string").fillna("<missing>").astype(str)
    for column in numeric:
        combined[column] = _numeric_values(combined[column], column)

    transformers = []
    if numeric:
        transformers.append(
            ("numeric", SimpleImputer(strategy="median", add_indicator=True), numeric)
        )
    if categorical:
        transformers.append(
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical)
        )
    classifier = RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=20,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=SEED,
    )
    pipeline = Pipeline(
        [
            ("features", ColumnTransformer(transformers)),
            ("classifier", classifier),
        ]
    )
    fit_idx, test_idx = train_test_split(
        np.arange(len(labels)),
        test_size=0.25,
        stratify=labels,
        random_state=SEED,
    )
    pipeline.fit(combined.iloc[fit_idx], labels[fit_idx])
    probabilities = pipeline.predict_proba(combined.iloc[test_idx])[:, 1]
    return float(roc_auc_score(labels[test_idx], probabilities))


def run_shift_check(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
) -> tuple[pd.DataFrame, float]:
    """Write feature-level shifts and print the adversarial-validation AUC."""
    report = feature_shift_report(train_df, validation_df)
    auc = adversarial_validation_auc(train_df, validation_df)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report.to_csv(OUTPUT_DIR / "feature_shift.csv", index=False)
    logger.info("Wrote feature shift report to %s", OUTPUT_DIR / "feature_shift.csv")
    print(report.to_string(index=False))
    print(pd.DataFrame([{"adversarial_validation_auc": auc}]).to_string(index=False))
    return report, auc
