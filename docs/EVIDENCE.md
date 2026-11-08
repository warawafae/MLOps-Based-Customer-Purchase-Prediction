# Evidence file

Each requirement of the brief is linked to a file in the repository, the command that reproduces it, and its status.
Status: **done** = verified, **verify** = exists but still has to be checked before the defense, **todo** = missing.

All commands are run from the project root with the virtual environment active (`source .venv/bin/activate`).

## 1. Reproducible repository

| Requirement | Proof | Command | Status |
|---|---|---|---|
| README with tree and install steps | `README.md` | open the file | todo |
| One command to run the pipeline | `dvc.yaml`, `dvc.lock` | `dvc repro` | done |
| Pinned dependencies | `requirements.txt` | `pip install -r requirements.txt` | verify |
| Automated tests | `tests/` | `pytest -q` | done (46 passed) |

## 2. Data and experiment chain

| Requirement | Proof | Command | Status |
|---|---|---|---|
| Data source and fingerprint | `data/raw/online_shoppers.csv.dvc` (md5 hash) | `dvc status` | done |
| Data dictionary | `docs/DATA_DICTIONARY.md` | open the file | todo |
| Parameters in one place | `params.yaml` | open the file | done |
| Metrics and artifacts per run | `reports/metrics_*.json`, `reports/comparison.json`, runs in MLflow (DagsHub) | `dvc metrics show` | done |
| Pipeline lineage | `dvc.yaml` stages: validate, prepare, split, train, evaluate, quality_gate | `dvc dag` | done |

## 3. Quality controls and quality gates

| Requirement | Proof | Command | Status |
|---|---|---|---|
| Data validation, accepted case | `evidence/data_validation_ACCEPTED.json` | `python -m src.data.validate` | done |
| Data validation, rejected case | `evidence/data_validation_REJECTED.json` (negative durations injected into a copy of the raw file) | `dvc repro` on the damaged file stops at `validate` | done |
| Model quality gate, accepted case | `evidence/gate_decision_ACCEPTED.json` | `dvc repro` | done |
| Model quality gate, rejected case | `evidence/gate_decision_REJECTED.json` (`min_recall` raised to 0.90) | `dvc repro` after editing `params.yaml` | done |
| Tests of the rules | `tests/test_validate.py`, `tests/test_quality_gate.py` | `pytest -q` | done |

## 4. Serving, packaging, CI/CD, release

| Requirement | Proof | Command | Status |
|---|---|---|---|
| API contract | `src/api/main.py` (Pydantic schema, OpenAPI at `/docs`) | `uvicorn src.api.main:app` then open `/docs` | done |
| API tests | to locate in `tests/` | `pytest -q` | verify |
| Model versioning | MLflow Model Registry `purchase-intention-model`, alias `champion` | see section 6 | done |
| Packaging | `Dockerfile`, image on GHCR | `docker build`, then run and call `/health` | verify |
| CI | `.github/workflows/` | GitHub Actions tab, last run green | verify |
| Infrastructure as code | `infrastructure/terraform/` | `terraform plan` | verify |
| Release strategy | to write in the README or the report: gate, then promote, then redeploy the service (the API loads the model at startup) | n/a | todo |

## 5. Observability

| Requirement | Proof | Command | Status |
|---|---|---|---|
| Input drift, stable scenario | `reports/monitoring/drift_stable.json` (status OK) | `python -m src.monitoring.drift --scenario stable` | done |
| Input drift, degraded scenario | `reports/monitoring/drift_degraded.json` (status CRITICAL) | `python -m src.monitoring.drift --scenario degraded` | done |
| Service metrics (errors, latency) | `reports/monitoring/probe_*.json` | `python -m src.monitoring.probe --scenario stable` (API running) | done |
| Model metric (predicted-buyer rate vs baseline) | `reports/monitoring/probe_degraded.json`, `baseline.json` | `python -m src.monitoring.probe --scenario degraded` | done |
| Failure scenarios | `probe_broken_client.json`, outage run `probe_stable_api_down.json` | stop the API, then `python -m src.monitoring.probe --scenario stable --label _api_down` | verify |
| Alert thresholds and decisions | `params.yaml` (section `monitoring`), `ACTIONS` in `src/monitoring/probe.py` and `drift.py` | open the files | done |

## 6. Lifecycle, feedback, reversibility

| Requirement | Proof | Command | Status |
|---|---|---|---|
| Feedback with real outcomes | `reports/monitoring/feedback_stable.json` (OK), `feedback_degraded.json` (ACTION_REQUIRED) | `python -m src.monitoring.feedback collect --scenario degraded`, then `evaluate` | done |
| Follow-up action | `action` field of the feedback report (check drift, then fix, retrain or roll back) | same | done |
| Promotion strategy | `params.yaml` (`promotion`), `src/models/promote.py` | `python -m src.models.promote` | done |
| Proof of non-promotion | `evidence/promotion_2_not_promoted.json`, `evidence/promotion_5_shared_registry_not_promoted.json` | `python -m src.models.promote` | done |
| Proof of promotion | `evidence/promotion_3_promoted.json` | margin lowered temporarily | done |
| Proof of rollback | `evidence/promotion_4_rollback.json` | `python -m src.models.rollback` | done |
| Decision journal | `reports/decision_log.jsonl` | `cat reports/decision_log.jsonl` | done |

## 7. Simulated, limited or not done (to state in the defense)

- **Traffic** used for monitoring is simulated: sessions sampled from the test set, with a scripted "degraded" variant.
- **Outcomes** in the feedback loop are simulated from the test labels. In production they would come from the order system.
- **Promotion and rollback demonstration** ran on the local registry, with the margin temporarily lowered from 0.01 to 0.005. On the shared DagsHub registry only the real policy was run (non-promotion).
- **Thresholds** (quality gate, drift, probe) are starting values derived from the baseline results with a margin, not from business data.
- **Model rollback needs a service restart**: the API loads the champion once, at startup.
- **Deployment to AWS ECS is manual**; the Terraform state is local to one machine.
- **Not implemented:** automatic retraining, alert delivery (email or chat), real production traffic.
