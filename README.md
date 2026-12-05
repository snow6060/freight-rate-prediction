# Freight Rate Prediction

## Overview

TODO: Describe the freight rate prediction project, goals, and expected outputs.

## Repo layout

```text
.
|-- data/
|-- reports/
|-- scorer_results/
|-- outputs/
|-- README.md
|-- requirements.txt
|-- requirements-dev.txt
|-- score.py
|-- Dockerfile
|-- dagger/
`-- TODO
```

TODO: Update this layout after the project structure is finalized.

## Setup

Use PowerShell 7:

```powershell
py -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

TODO: Document Python version, OS prerequisites, environment variables, and any optional setup steps.

## Data placement

Place the project data under `data/`:

- `data/train_test.csv`
- `data/validation.csv`
- `data/validation_predictions_template.csv`
- `data/december_chart_inputs.csv`

TODO: Replace or reconcile these names with the final dataset paths and add data schema details.

TODO: Document data download or generation steps if applicable.

## How to run

### Train

```powershell
TODO: python train.py --TODO
```

TODO: Describe training inputs, model artifacts, parameters, and output locations.

### Predict

```powershell
TODO: python predict.py --TODO
```

TODO: Describe validation and December prediction inputs and output files.

### Score

```powershell
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

TODO: Document the meaning of the score outputs and the generated chart location.

## Validation approach

TODO: Describe the train/validation split, cross-validation strategy, metrics, baseline comparisons, leakage prevention, and final model selection.

TODO: Record validation results in a summary table.

## Docker/Dagger usage

TODO: Document Docker build and run commands.

```powershell
TODO: docker build ...
TODO: docker run ...
```

TODO: Document Dagger setup and pipeline commands.

```powershell
TODO: dagger call ...
```

## Time log summary

| Activity | Time spent | Notes |
|---|---:|---|
| TODO: Discovery and data review | TODO | TODO |
| TODO: Data preparation | TODO | TODO |
| TODO: Feature engineering | TODO | TODO |
| TODO: Model training | TODO | TODO |
| TODO: Validation | TODO | TODO |
| TODO: Prediction outputs | TODO | TODO |
| TODO: Scoring and reporting | TODO | TODO |
| **Total** | **TODO** |  |
