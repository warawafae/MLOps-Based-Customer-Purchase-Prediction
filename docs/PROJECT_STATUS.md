# Project Status: Online Purchase Intention Prediction (MLOps Pipeline)

> Status snapshot. The entry points are `README.md` (how to run), `docs/EVIDENCE.md` (requirement to proof),
> `docs/DATA_DICTIONARY.md` and `docs/RELEASE_STRATEGY.md`.

**Last updated:** 2026-11-10

## 1. Summary

**Goal:** predict whether an online shopping session ends in a purchase (`Revenue`) and deliver the model through a reproducible, controlled MLOps lifecycle.

**Repository:** https://github.com/warawafae/MLOps-Based-Customer-Purchase-Prediction

**Dataset:** UCI Online Shoppers Purchasing Intention (`data/raw/online_shoppers.csv`).

**Where we are:** the technical work is complete: two models, data and model quality gates, MLflow registry with controlled promotion and rollback, API with tests, Docker image published by CI, AWS ECS deployment, monitoring and a feedback loop. What remains is the final report, the slides and the defense script.

| Component | Status |
|---|---|
| Cleaning, preprocessing, split | Done |
| Two models (Logistic Regression, Random Forest), evaluation and comparison | Done |
| DVC pipeline (6 stages) with Google Drive remote | Done |
| Data validation gate and model quality gate | Done, accepted and rejected cases saved in `evidence/` |
| MLflow tracking (DagsHub) and Model Registry (`champion` / `challenger` / `previous`) | Done |
| Promotion rule, non-promotion proof, rollback | Done |
| FastAPI service, API tests | Done |
| Docker image, CI, publication to GHCR | Done, workflows green |
| Terraform and AWS ECS deployment | Done, deployment is manual |
| Monitoring: input drift, API probe, feedback loop | Done, on simulated traffic |
| README, evidence file, data dictionary, release strategy | Done |
| Final report, slides, defense script | Remaining |

## 2. What changed since the previous snapshot (added by Soumia)

| Area | What was added | Where |
|---|---|---|
| Data gate | Checks the raw data against a contract (schema, types, ranges, categories, missing values, target rate). A failure stops the pipeline | `src/data/validate.py`, stage `validate`, section `validation` of `params.yaml` |
| Second model | Random Forest trained next to Logistic Regression, one MLflow run each; both settings live in `params.yaml` (`train`) | `src/models/train.py` |
| Evaluation of both models | Per-model metrics, comparison file, `metrics.json` now holds the best model (same format as before) | `src/models/evaluate.py`, `reports/` |
| Model quality gate | Minimum recall, precision, F1 and AUC; decision with reasons; a rejection stops the pipeline | `src/models/quality_gate.py`, stage `quality_gate` |
| Promotion and rollback | `promote.py` registers the model accepted by the gate and compares it with the champion (margin rule); `rollback.py` swaps `champion` and `previous`; every decision goes to the journal | `src/models/promote.py`, `rollback.py`, `reports/decision_log.jsonl` |
| Retired script | `src/models/register.py` was removed: it moved `champion` to the best F1 with no gate and no margin. Promotion now goes only through `promote.py` | |
| Monitoring | Input drift (PSI per feature), API probe (errors, latency, share of predicted buyers), feedback loop (real performance from outcomes) | `src/monitoring/` |
| API | One-line fix: the model is loaded with `mlflow.sklearn.load_model`, so `/predict` now returns probabilities. 11 contract tests with a stub model | `src/api/main.py`, `tests/test_api.py` |
| Dependencies | Pinned to the versions used for training (the API loads a pickled scikit-learn pipeline) | `requirements.txt` |
| Makefile | Shortcuts for the lifecycle steps, and a fix for `clean` | `Makefile` |
| Documentation | README, evidence matrix, data dictionary, release strategy | `README.md`, `docs/` |
| Evidence | Accepted and rejected cases, promotion, non-promotion and rollback records | `evidence/`, `reports/monitoring/` |

Tests: **57 passed** (cleaning 3, preprocessing 5, data validation 8, quality gate 4, promotion 5, drift 6, probe 9, feedback 6, API 11).

## 3. Data

| Property | Value |
|---|---|
| Raw dataset | 12,330 rows x 18 columns |
| Missing values | 0 |
| Exact duplicate rows | 125 (removed in cleaning) |
| Clean dataset | 12,205 rows x 18 columns |
| Target | `Revenue` (1 = purchase), about 15.6% positive: imbalanced |

Column meanings, ranges and treatments: `docs/DATA_DICTIONARY.md`.

## 4. Data preparation and split

| Step | File | Description |
|---|---|---|
| Cleaning | `src/data/prepare.py` | Removes duplicates, converts `Weekend` and `Revenue` to 0/1. Learns nothing from the data, so it is safe before the split |
| Configuration | `params.yaml` | `preprocessing`, `split`, `train`, `validation`, `quality_gate`, `registry`, `promotion`, `monitoring` |
| Preprocessor | `src/features/preprocessing.py` | `build_preprocessor()` returns an unfitted `ColumnTransformer` built from `params.yaml` (58 columns on the clean data) |
| Split | `src/data/split.py` | Stratified 80/20, `random_state: 42`: 9,764 train rows and 2,441 test rows, 15.6% positives in both |

| Feature group | Transformation | Reason |
|---|---|---|
| `Administrative_Duration`, `Informational_Duration`, `ProductRelated`, `ProductRelated_Duration`, `PageValues` | `log1p`, then scaling | Strong skew and many zeros |
| `Administrative`, `Informational`, `BounceRates`, `ExitRates`, `SpecialDay` | scaling | Comparable scales |
| `Month`, `VisitorType`, `OperatingSystems`, `Browser`, `Region`, `TrafficType` | one-hot encoding | The integer columns are category labels. Rare categories (under 1%) are grouped, unseen values do not crash |
| `Weekend` | passthrough | Already 0/1 |

**Leakage rule:** anything that learns from the data is fitted on the training set only, inside the pipeline.

## 5. Training and evaluation

`train.py` trains every model listed in `params.yaml` (`train`) inside a scikit-learn `Pipeline` (preprocessor and classifier), one MLflow run per model, and saves `models/<name>_pipeline.joblib` and `models/run_ids.json`. Both models use `class_weight: balanced`.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 86.77% | 55.26% | 81.15% | 65.75% | 92.58% |
| Random Forest | 86.85% | 55.27% | 83.77% | 66.60% | 92.88% |

The F1 gain of Random Forest is +0.0085, below the promotion margin (0.01), so it is **not** promoted over the current champion. The best model is selected on test-set F1, so its score is slightly optimistic. Cross-validation would be the cleaner protocol (known limit).

## 6. Quality gates

| Gate | File | Rule | Evidence |
|---|---|---|---|
| Data | `src/data/validate.py` | 18 expected columns, numeric types, no negative counts or durations, rates in [0, 1], allowed months and visitor types, boolean columns, at most 1% missing, positive rate between 5% and 40%. Duplicates only warn | `evidence/data_validation_ACCEPTED.json`, `_REJECTED.json` |
| Model | `src/models/quality_gate.py` | recall >= 0.75, precision >= 0.40, F1 >= 0.60, ROC-AUC >= 0.88 for a model to be accepted | `evidence/gate_decision_ACCEPTED.json`, `_REJECTED.json` |

A rejection exits with code 1, which stops `dvc repro`.

## 7. MLflow, registry, promotion and rollback

**Tracking server:** DagsHub. Set `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` in `.env` (never committed). Without them, runs go to a local `mlflow.db`. Experiment: `purchase-intention`.

| Script | Role |
|---|---|
| `train.py` | One run per model, run ids written to `models/run_ids.json` |
| `evaluate.py` | Logs the metrics of each model into its own run, writes the reports |
| `quality_gate.py` | Writes `reports/gate_decision.json` |
| `promote.py` | Registers the accepted model and decides about `champion` |
| `rollback.py` | Swaps `champion` and `previous` |

**Aliases** on `purchase-intention-model`: `champion` (in production), `challenger` (registered but not promoted), `previous` (target of a rollback).

**Promotion rule** (`params.yaml`, `promotion`): F1 at least 0.01 higher than the champion and recall dropping by at most 0.02. Every decision is appended to `reports/decision_log.jsonl`.

**Registry state:** version 1 is the `champion` (Logistic Regression), version 2 is the `challenger` (Random Forest, not promoted).

**Important:** the API loads the champion **once, at startup**. After a promotion or a rollback, restart or redeploy the service. Details: `docs/RELEASE_STRATEGY.md`.

## 8. Reproducible pipeline with DVC

```text
validate -> prepare -> split -> train -> evaluate -> quality_gate
```

| Stage | Main outputs |
|---|---|
| `validate` | `reports/data_validation.json` (committed to Git) |
| `prepare` | `data/processed/clean.csv` |
| `split` | `data/split/X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv` |
| `train` | `models/logistic_regression_pipeline.joblib`, `models/random_forest_pipeline.joblib`, `models/run_ids.json` |
| `evaluate` | `reports/comparison.json`, `reports/metrics.json` (best model), `reports/metrics_<model>.json` |
| `quality_gate` | `reports/gate_decision.json` (committed to Git) |

- **Git:** code, config, tests, docs, `dvc.yaml`, `dvc.lock`, `.dvc` files, and the small evidence reports.
- **DVC:** the dataset and the pipeline outputs. **Remote:** a shared Google Drive folder. Each person keeps the OAuth client id and secret in `.dvc/config.local` (never committed). The saved Drive login can expire: delete the matching folder in `~/.cache/pydrive2fs/` and log in again.
- **Neither:** `mlruns/`, `mlflow.db`, `.env`.

## 9. Serving, CI/CD and deployment

| Part | Description |
|---|---|
| API | `src/api/main.py`: `GET /health`, `GET /model-info`, `POST /predict` (class and probability). Strict input schema, invalid input returns `422`. Loads `models:/purchase-intention-model@champion` |
| API tests | `tests/test_api.py`: 11 tests with a stub model (no MLflow server needed) |
| Docker | `Dockerfile` (Python 3.12), `compose.yaml` |
| CI | `.github/workflows/ci.yaml`: tests on every push and pull request |
| Image publication | `.github/workflows/publish-ghcr.yaml`: builds and publishes `ghcr.io/warawafae/purchase-intention-api` after CI succeeds, tags `latest` and `sha-<commit>` |
| Infrastructure | `infrastructure/terraform/`: VPC, security group limited to one IP, ECS cluster and service (Fargate, eu-north-1), CloudWatch logs |
| Deployment | Manual on purpose: the image tag is chosen by a person (Terraform variable `container_image`) |

CI runs the tests but not the data pipeline, which needs the DVC remote credentials.

## 10. Monitoring and feedback (separate from the API)

| Check | Command | What it measures | Alerts |
|---|---|---|---|
| Input drift | `python -m src.monitoring.drift --scenario stable\|degraded` | PSI per feature against the training data | warning at 0.10, critical at 0.25, two critical features make the batch critical |
| API probe | `python -m src.monitoring.probe --scenario stable\|degraded\|broken_client` | error rate, latency, share of predicted buyers against a saved baseline | errors 1% / 5%, p95 latency 500 / 1500 ms, buyer rate change 25% / 50% |
| Feedback loop | `python -m src.monitoring.feedback collect\|evaluate --scenario ...` | real recall, precision, F1 and AUC from the outcomes known so far, with a 95% interval | acts only when the whole interval is below the quality gate |

Each alert has an action in its report (`reports/monitoring/`). After a change of champion, save the probe baseline again: `python -m src.monitoring.probe --scenario stable --save-baseline`. The traffic and the outcomes are **simulated** from the test set.

## 11. How to run

```bash
git clone https://github.com/warawafae/MLOps-Based-Customer-Purchase-Prediction
cd MLOps-Based-Customer-Purchase-Prediction
python3 -m venv .venv && source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env            # fill in the MLflow (DagsHub) values

dvc pull                        # or put the raw CSV at data/raw/online_shoppers.csv
dvc repro                       # validate, prepare, split, train, evaluate, quality gate
make test                       # expect: 57 passed
make promote                    # register the gate's choice and compare it with the champion
make api                        # serve the champion on http://127.0.0.1:8000 (docs at /docs)
```

| Make target | Command |
|---|---|
| `install`, `test`, `api`, `api-dev` | install, `pytest -q`, `uvicorn` |
| `prepare`, `split`, `train`, `evaluate` | `uv run python -m src.<module>` |
| `pipeline` | `uv run dvc repro` |
| `validate`, `gate` | data validation, model quality gate |
| `promote`, `rollback` | promotion and rollback |
| `drift`, `probe`, `feedback` | monitoring checks (probe and feedback need the API running) |
| `mlflow-ui` | `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db` |
| `dvc-repro`, `dvc-status`, `dvc-push`, `dvc-pull` | the matching `dvc` command |
| `clean` | removes `__pycache__` folders |

## 12. Project structure

```text
MLOps-Based-Customer-Purchase-Prediction/
├── .github/workflows/        ci.yaml, publish-ghcr.yaml
├── data/                     raw, processed, split (DVC-managed)
├── docs/                     PROJECT_STATUS.md, EVIDENCE.md, DATA_DICTIONARY.md, RELEASE_STRATEGY.md
├── evidence/                 accepted and rejected cases, promotion and rollback records
├── infrastructure/terraform/ AWS ECS deployment
├── models/                   trained pipelines (DVC-managed)
├── reports/                  metrics, gate decisions, decision_log.jsonl, monitoring/
├── src/
│   ├── api/main.py
│   ├── data/                 validate.py, prepare.py, split.py
│   ├── features/preprocessing.py
│   ├── models/               train.py, evaluate.py, quality_gate.py, promote.py, rollback.py
│   └── monitoring/           drift.py, probe.py, feedback.py, scenarios.py
├── tests/                    57 tests
├── Dockerfile, compose.yaml, Makefile
├── params.yaml, dvc.yaml, dvc.lock
└── requirements.txt, README.md
```

## 13. Remaining work and decisions

**To produce**

1. Final report, built around `docs/EVIDENCE.md`.
2. Slides and the defense script: 15 minutes (business need first, then the lifecycle, a nominal demo and one controlled failure), then 10 minutes of questions. Each person presents an identifiable part.

**To decide or check**

- The group has two members while the brief expects three: tell the teacher and say it in the report.
- Whether AWS ECS is acceptable under "paid cloud is out of scope". Fallback: the local `docker compose` as the main demo, ECS as a screenshot.
- Run the published image once and call `/health` and `/predict` (the last unverified row of the evidence file).
- `data/processed/online_shoppers.csv.dvc` (12,330 x 29, already encoded) is not used by any stage. Remove it so nobody trains on it by mistake.

**Known limits and ideas**

- Cross-validation and decision-threshold tuning (precision 55% against recall 81%) are not done.
- No automatic retraining, no alert delivery, no real production traffic; Terraform state is local to one machine.
