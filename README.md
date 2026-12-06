# Freight Rate Prediction

## Overview

This project predicts posted freight rates for future loads. It uses an expanding
time-based validation strategy and trains a LightGBM rate-per-mile model. The final
feature preset omits `market_index` and `quote_signal` because their behavior shifted
between development and validation data.

## Repository layout

```text
data/          Local input data (not committed)
notebooks/     Exploratory analysis
reports/       Final report
src/           Data, features, models, validation, and prediction code
tests/         Automated tests
outputs/       Intermediate validation results (not committed)
scorer_results/Generated score chart (not committed)
score.py       Submission file validator and chart generator
Dockerfile     Reproducible inference and scoring environment
```

## Setup

Use Python 3.12 and PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

Place the provided files in `data/`:

- `train-test.csv` (also accepts `train_test.csv`)
- `validation.csv`
- `validation-predictions-template.csv` (also accepts `validation_predictions_template.csv`)
- `december-chart-inputs.csv` (also accepts `december_chart_inputs.csv`)

Input data is excluded from Git and from the Docker image.

## Run locally

Run the complete validation, prediction, and scoring workflow from the repository root:

```powershell
python -m src.pipeline
```

The pipeline runs the time-fold matrix, feature shift check, city holdout, leakage
demonstration, and final prediction generation. It then invokes the unchanged
`score.py` to validate the CSVs and create `scorer_results/candidate_december.png`.
It stops immediately if any step fails. The final model is refit on all development
rows using the final feature preset; December coordinates are derived from training
data without modifying the input file.

## Validation summary

The feature ablation's lowest mean clean MAE was `mi0_q1_geo1` ($58.32). The final
preset is `mi0_q0_geo1` (mean clean MAE $78.67; fold clean MAEs $141.90, $52.13, and
$41.98), chosen to avoid the observed `quote_signal` shift. Adversarial validation
distinguished development from validation inputs with AUC 0.846.

Across five seeded city holdouts, mean clean MAE was $45.57 and mean all-row MAE was
$111.53. The final validation labels are unavailable locally, so these results are
development diagnostics, not a measured score on the November-December loads.

## Docker

Install Docker Desktop with Linux containers enabled. From the repository root, build
the image:

```powershell
docker build -t freight-rate-prediction:latest .
$project = (Get-Location).Path
```

Run final prediction generation. The data directory is mounted read-only, and the
repository root is mounted separately for the generated files:

```powershell
docker run --rm `
  --mount "type=bind,source=${project}\data,target=/app/data,readonly" `
  --mount "type=bind,source=${project},target=/app/artifacts" `
  freight-rate-prediction:latest `
  --predictions /app/artifacts/validation_predictions.csv `
  --december-predictions /app/artifacts/december_predictions.csv
```

Run the scorer in the same image:

```powershell
docker run --rm `
  --mount "type=bind,source=${project}\data,target=/app/data,readonly" `
  --mount "type=bind,source=${project},target=/app/artifacts" `
  --entrypoint python `
  freight-rate-prediction:latest `
  score.py `
  --predictions /app/artifacts/validation_predictions.csv `
  --december-predictions /app/artifacts/december_predictions.csv `
  --output-dir /app/artifacts/scorer_results
```


