# Learn CI/CD Demo

A small Python project for learning CI/CD with GitHub Actions. It contains unit tests for basic calculator functions and an Iris flower classifier that logs models and metrics with MLflow.

## What is included

- Calculator functions: add, subtract, multiply, and divide
- Iris classification with scikit-learn
- MLflow experiment tracking and model registration
- pytest unit tests
- GitHub Actions workflows for Python testing, linting, and CI demonstrations

## Project structure

```text
.
├── .github/workflows/
│   ├── github-actions-demo.yml  # Basic GitHub Actions demonstration
│   ├── ml-ci.yml                # Python matrix tests for the ML project
│   └── python-app.yml           # Linting, testing, and JUnit result upload
├── src/
│   ├── calculator/
│   │   └── operations.py        # Calculator operations
│   └── ml_project/
│       ├── data.py              # Iris dataset loading and splitting
│       ├── model.py             # Training and evaluation functions
│       ├── train.py             # Train and register a model in MLflow
│       ├── predict.py           # Load and test a registered model
│       ├── alias.py             # Assign and use a champion-model alias
│       ├── promote.py           # Promote a model that beats the champion
│       └── promote_environment.py
│                                # Copy the champion to a production model
└── tests/
    ├── test_operations.py
    ├── test_data.py
    └── test_model.py
```

## Requirements

- Python 3.10 or newer
- pip
- Dependencies in `requirements.txt`:
  - pytest
  - NumPy
  - scikit-learn
  - MLflow

The GitHub Actions workflows test Python 3.10 through 3.13.

## Local setup

From the repository root, create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\activate
```

## Run the tests

Set `PYTHONPATH` so Python can find the source packages:

```bash
PYTHONPATH=src pytest -v
```

The test suite covers:

- Calculator arithmetic and division-by-zero behavior
- Iris dataset loading and train/test splitting
- Model training, prediction shape, and an accuracy threshold of at least 90%

## Train and track the Iris model

The training scripts expect an MLflow tracking server at `http://127.0.0.1:5000`.

Start the MLflow UI in one terminal:

```bash
mlflow server --host 127.0.0.1 --port 5000
```

In another terminal, with the virtual environment active, run:

```bash
PYTHONPATH=src python src/ml_project/train.py
```

This trains a standardized logistic regression pipeline, records parameters and accuracy, and registers the model as `iris-classifier`.

Open <http://127.0.0.1:5000> to inspect experiments, runs, metrics, and registered models.

## Use and promote registered models

After a model has been registered, try the example inference scripts:

```bash
PYTHONPATH=src python src/ml_project/predict.py
PYTHONPATH=src python src/ml_project/alias.py
```

Additional promotion examples are:

```bash
PYTHONPATH=src python src/ml_project/promote.py
PYTHONPATH=src python src/ml_project/promote_environment.py
```

- `promote.py` trains a candidate model and compares it with the current `champion` alias.
- `promote_environment.py` registers the champion in `iris-classifier-prod` and assigns the production `champion` alias.
- `predict.py` loads the first registered version directly.
- `alias.py` assigns version 1 of `iris-classifier` to the `champion` alias, then runs predictions through that alias.

MLflow model version and alias names may need to exist before running the examples.

## GitHub Actions workflows

Workflows run automatically on pushes or pull requests to `main`, except for `github-actions-demo.yml`, which runs on every push.

| Workflow | Purpose |
| --- | --- |
| `github-actions-demo.yml` | Prints runner and repository information; demonstrates basic workflow syntax |
| `ml-ci.yml` | Tests on Python 3.10, 3.11, 3.12, and 3.13 |
| `python-app.yml` | Runs flake8 checks, pytest, and uploads JUnit XML artifacts |

The test workflows install `requirements.txt` and run pytest with `PYTHONPATH=src`.
