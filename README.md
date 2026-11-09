# MLOps-Based Customer Purchase Prediction

Predicts whether an online shopping session ends in a purchase, from browsing behavior.
The goal is not the model itself (a Logistic Regression and a Random Forest are compared) but the
**lifecycle around it**: reproducible data and training, automatic quality gates, a controlled promotion
with rollback, a served API, monitoring and a feedback loop.

**Data:** UCI *Online Shoppers Purchasing Intention*: 12,330 sessions, 17 features, target `Revenue`
(about 15.6% of sessions end in a purchase). 125 duplicate rows are removed.

| Model (test set) | F1 | Recall | Precision | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.657 | 0.812 | 0.553 | 0.926 |
| Random Forest | 0.666 | 0.838 | 0.553 | 0.929 |

The gain of Random Forest (+0.0085 F1) is below the promotion margin (0.01), so it is **not** promoted
over the current champion. See *Promotion* below.

## Lifecycle

```
raw CSV -> validate (data gate) -> prepare -> split -> train (2 models, MLflow)
        -> evaluate -> quality_gate (model gate) -> promote (registry alias "champion")
        -> API loads the champion -> monitoring (drift, probe, feedback)
```

## Repository

```
data/                 raw and generated data, versioned with DVC (not in Git)
src/data/             validate.py, prepare.py, split.py
src/features/         preprocessing.py (scikit-learn pipeline built from params.yaml)
src/models/           train.py, evaluate.py, quality_gate.py, promote.py, rollback.py
src/api/              main.py (FastAPI service)
src/monitoring/       drift.py, probe.py, feedback.py, scenarios.py
tests/                pytest suite (57 tests)
reports/, evidence/   generated reports, and the saved evidence of accepted and rejected cases
docs/                 EVIDENCE.md (requirement -> proof), PROJECT_STATUS.md
infrastructure/       Terraform for AWS ECS
.github/workflows/    ci.yaml (tests), publish-ghcr.yaml (Docker image)
dvc.yaml, params.yaml pipeline definition and all parameters
```

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate     # Python 3.12
pip install -r requirements.txt
cp .env.example .env                                   # fill in the MLflow (DagsHub) values
```

Get the data: `dvc pull` if you have access to the shared Drive remote, otherwise download the dataset
from UCI and save it as `data/raw/online_shoppers.csv` (DVC checks its fingerprint).

```bash
dvc repro      # validate, prepare, split, train, evaluate, quality gate
pytest -q      # 57 tests
```

`make test`, `make dvc-repro`, `make api` and `make mlflow-ui` are shortcuts (they use `uv`).

## Configuration

Every decision lives in `params.yaml`: column groups, split, model hyperparameters, data validation limits,
quality gate thresholds, promotion rule, monitoring thresholds. DVC re-runs only the stages affected by a change.
Secrets (MLflow URI and credentials) live in `.env`, which is never committed.

## Quality gates

- **Data gate** (`src/data/validate.py`): schema, types, ranges, categories, missing values, target rate.
  A failure stops the pipeline. Evidence: `evidence/data_validation_ACCEPTED.json` and `_REJECTED.json`.
- **Model gate** (`src/models/quality_gate.py`): recall >= 0.75, precision >= 0.40, F1 >= 0.60, ROC-AUC >= 0.88.
  Evidence: `evidence/gate_decision_ACCEPTED.json` and `_REJECTED.json`.

## Promotion and rollback

Models are versioned in the MLflow Model Registry (`purchase-intention-model`). Aliases: `champion`
(in production), `challenger` (registered, not promoted), `previous` (target of a rollback).

```bash
python -m src.models.promote        # register the gate's choice, compare with the champion
python -m src.models.rollback       # champion <-> previous
```

A candidate replaces the champion only if its F1 is at least 0.01 higher and its recall drops by at most 0.02.
Every decision is appended to `reports/decision_log.jsonl`. **The API loads the champion at startup:
after a promotion or rollback, restart or redeploy the service.**

## Serving

```bash
uvicorn src.api.main:app --port 8000      # or: make api
```

`GET /health`, `GET /model-info`, `POST /predict` (class and probability), interactive docs at `/docs`.
Invalid inputs return `422`. The image is built by GitHub Actions and published to
`ghcr.io/warawafae/purchase-intention-api` (tag `sha-<commit>`). Run it with the MLflow variables:

```bash
docker run --rm -p 8000:8000 --env-file .env ghcr.io/warawafae/purchase-intention-api:latest
```

Deployment to AWS ECS is described in `infrastructure/terraform/` and is **manual** on purpose: someone
chooses which image tag to deploy. A service rollback means deploying the previous tag.

## Monitoring (separate from the API)

```bash
python -m src.monitoring.drift --scenario stable|degraded        # input drift (PSI per feature)
python -m src.monitoring.probe --scenario stable|degraded|broken_client   # errors, latency, share of predicted buyers
python -m src.monitoring.feedback collect --scenario degraded     # log sessions and predictions
python -m src.monitoring.feedback evaluate --scenario degraded    # real performance from the outcomes
```

Alerts: PSI >= 0.10 warning and >= 0.25 critical (two critical features make the batch critical); error rate 1% / 5%;
p95 latency 500 ms / 1500 ms; predicted-buyer rate change 25% / 50% against the saved baseline. Each alert
has an action in the report. The feedback check acts only when the 95% interval of a metric is below the gate.
Reports are in `reports/monitoring/`.

## Release strategy

How a model or a new version of the service reaches production, and how each is rolled back: see `docs/RELEASE_STRATEGY.md`.

## Evidence and limits

`docs/EVIDENCE.md` links each requirement to a file and a command. Simulated or limited: the monitoring traffic
and the outcomes of the feedback loop are simulated from the test set; the promotion demonstration used a
temporarily lowered margin on a local registry; CI runs the tests but not the data pipeline (it needs the
DVC remote credentials); ECS deployment and the Terraform state are manual and local.
