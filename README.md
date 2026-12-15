# Online Purchase Intention — End-to-End MLOps

<p align="center">
  <strong>From raw browsing sessions to a governed, deployable purchase-prediction API.</strong>
</p>

<p align="center">
  <a href="https://github.com/warawafae/MLOps-Based-Customer-Purchase-Prediction/actions/workflows/ci.yaml">
    <img alt="CI" src="https://github.com/warawafae/MLOps-Based-Customer-Purchase-Prediction/actions/workflows/ci.yaml/badge.svg?branch=main">
  </a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="DVC pipeline" src="https://img.shields.io/badge/Pipeline-DVC-945DD6?logo=dvc&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white">
  <img alt="AWS ECS Fargate" src="https://img.shields.io/badge/Deployment-AWS%20ECS%20Fargate-FF9900?logo=amazonaws&logoColor=white">
</p>

This project predicts whether an online shopping session will end in a purchase. It demonstrates the **full model lifecycle**, not just model fitting: data validation, reproducible training, measurable quality gates, controlled model promotion, API serving, deployment, monitoring, and rollback.

> **The key design choice:** model releases and service releases are separate. A model is promoted in MLflow; API code is packaged as a Docker image. Promoting a model does not rebuild the image, and deployment decisions remain deliberate and manual.

## At a glance

| | |
|---|---|
| **Problem** | Binary classification of session purchase intent (`Revenue`) |
| **Dataset** | UCI Online Shoppers Purchasing Intention: 12,330 sessions, 17 input features, about 15.6% purchases |
| **Models** | Logistic Regression and Random Forest |
| **Pipeline** | DVC stages, configurable with `params.yaml` |
| **Experiment tracking and registry** | MLflow; configured for DagsHub in the shared setup |
| **Serving** | FastAPI, packaged with Docker |
| **Cloud** | AWS ECS on Fargate, infrastructure provisioned with Terraform |
| **CI and image publishing** | GitHub Actions and GitHub Container Registry (GHCR) |
| **Monitoring** | Python checks for input drift, API behavior, and delayed outcomes |

## Architecture and lifecycle

```mermaid
flowchart LR
  subgraph Model["Model lifecycle"]
    A[Raw CSV] --> B[Validate data]
    B --> C[Clean and split]
    C --> D[Preprocess and train]
    D --> E[Evaluate models]
    E --> F[Model quality gate]
    F -->|Manual promotion| G[(MLflow Model Registry)]
  end

  subgraph Service["Service release"]
    H[Code or dependency change] --> I[GitHub Actions tests]
    I --> J[Build and publish image to GHCR]
    J -->|Manual image selection| K[ECS Fargate API]
  end

  T[Terraform initial infrastructure provisioning] --> K
  G -->|Load champion when the API starts| K
  K -.-> L[Manual monitoring checks]
```

### Two release paths

| Release | What changes | How it reaches production |
|---|---|---|
| **Model** | The registered model version behind the `champion` alias | Run the training pipeline, pass the model gate, run `make promote`, then restart/redeploy the ECS service so the API loads the new champion |
| **Service** | API code, dependencies, or container configuration | CI tests the code; after a successful push to `main`, GitHub Actions publishes an image to GHCR; a person chooses the tag and updates the ECS service |

The Docker image contains the API source and Python dependencies—not the trained model. At startup, the API loads `models:/purchase-intention-model@champion` from MLflow and keeps it in memory. An already-running API does not automatically notice an alias change.

See the [release strategy](docs/RELEASE_STRATEGY.md).

## Model results

Reported results on the stratified test set:

| Model | F1 | Recall | Precision | ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.657 | 0.812 | 0.553 | 0.926 |
| Random Forest | 0.666 | 0.838 | 0.553 | 0.929 |

Random Forest improves F1 by **0.0085** over Logistic Regression. The configured promotion rule requires at least **0.01** F1 improvement, so this result alone is not enough to replace an existing champion.

## Reproducible training pipeline

Run `dvc repro` from the repository root:

```text
raw CSV
  → validate
  → prepare
  → split
  → train
  → evaluate
  → quality_gate
```

| Stage | What it does |
|---|---|
| `validate` | Checks schema, row count, missingness, types, ranges, categories, boolean values, target balance, and duplicate rate |
| `prepare` | Removes duplicate rows and converts `Weekend` and `Revenue` to 0/1 |
| `split` | Creates a stratified 80/20 train/test split |
| `train` | Fits Logistic Regression and Random Forest pipelines; logs runs and artifacts to MLflow |
| `evaluate` | Reports precision, recall, F1, ROC-AUC, and confusion matrices |
| `quality_gate` | Accepts only models meeting all configured minimum metrics |

The feature transformer is fitted within each scikit-learn pipeline, on training data only:

- Skewed numeric features: `log1p`, then standard scaling.
- Other numeric features: standard scaling.
- Categorical features: one-hot encoding, with rare categories grouped.
- `Weekend`: passed through as a binary feature.

### Quality gates

**Data gate** — an error-level failure stops `dvc repro`. Duplicate rate is reported as a warning and duplicates are removed in preparation.

**Model gate** — a model must meet every threshold:

| Metric | Minimum |
|---|---:|
| Recall | 0.75 |
| Precision | 0.40 |
| F1 | 0.60 |
| ROC-AUC | 0.88 |

After passing the gate, promotion compares the candidate with the current champion. It requires an F1 improvement of at least **0.01**, with recall dropping by no more than **0.02**.

Decisions—including refusals and non-promotions—are recorded in `reports/decision_log.jsonl`.

### Model registry aliases

- `champion` — the version the API should serve.
- `challenger` — an accepted candidate that was not promoted.
- `previous` — the former champion, available for model rollback.

Promotion and rollback commands:

```bash
make promote
make rollback
```

Both operations change registry state; neither rebuilds the Docker image nor redeploys ECS automatically.

## Quick start

### 1. Install

Use Python 3.12. Create and activate a virtual environment, then install the project requirements and `uv` (DVC stages invoke `uv run`).

**macOS / Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt uv
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt uv
```

### 2. Configure data and MLflow

Copy `.env.example` to `.env` and set the MLflow tracking URI and credentials for the registry you intend to use. Keep credentials out of Git.

Retrieve the DVC-managed dataset if you have access to the configured remote:

```bash
dvc pull
```

Otherwise, download the [UCI dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention) and place the CSV at `data/raw/online_shoppers.csv`.

### 3. Run the pipeline and tests

```bash
dvc repro
pytest -q
```

Useful DVC commands:

```bash
dvc dag       # visualize stage dependencies
dvc status    # check data and pipeline changes
dvc push      # upload DVC-tracked artifacts to the configured remote
```

## Run the API

The API must be able to access an MLflow registry containing a `champion` model.

Start it locally with:

```bash
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Basic service health response |
| `GET /model-info` | Model name, alias, and registry URI configured for the API |
| `POST /predict` | Validates session features and returns a prediction and purchase probabilities |
| `/docs` | Interactive OpenAPI documentation |

The web interface is available at `/app/` when served by the API.

Invalid request bodies return `422`. The API validates the input schema and loads the champion once at startup.

## Monitoring and feedback

The monitoring tools are separate commands, not a continuous collector running inside ECS:

```bash
python -m src.monitoring.drift --scenario degraded

# The API must be running for probe and feedback collection.
python -m src.monitoring.probe --scenario stable --save-baseline
python -m src.monitoring.probe --scenario degraded
python -m src.monitoring.feedback collect --scenario degraded
python -m src.monitoring.feedback evaluate --scenario degraded
```

| Check | Signal | Configured thresholds |
|---|---|---|
| Input drift | PSI per feature | Warning at 0.10; critical at 0.25. Two critical features make the batch critical |
| API probe | Error rate and p95 latency | Warning/critical: 1%/5% errors; 500/1500 ms latency |
| Prediction behavior | Predicted-buyer rate vs saved baseline | Warning/critical at 25%/50% relative change |
| Delayed feedback | Recall, precision, F1, and ROC-AUC against outcomes | Acts only when the 95% confidence interval is below a quality-gate threshold |

Reports are written to `reports/monitoring/`.

In the current demonstration, monitoring batches and feedback outcomes are simulated from the test set. These checks do not automatically alert, retrain, or roll back a model. ECS container logs are sent to CloudWatch separately.

## CI, container image, and AWS

- **CI:** GitHub Actions runs the test suite on pushes and pull requests to `main`.
- **Image publishing:** After CI succeeds for a push to `main`, GitHub Actions builds and publishes `ghcr.io/warawafae/purchase-intention-api` with `latest` and `sha-<commit>` tags.
- **Initial infrastructure provisioning:** Terraform was used to provision the AWS infrastructure, including the VPC, networking, security group, ECS cluster, Fargate task definition, and ECS service.
- **Initial application deployment:** The initial AWS deployment was performed using the provisioned Terraform infrastructure.
- **Subsequent application releases:** New Docker image versions are deployed manually through the AWS ECS Console. This involves creating a new task definition revision with the selected image tag and updating the existing ECS service.
- **Model update:** After promotion, force a new ECS deployment (or restart the service) to make the API load the current champion. This uses the existing image unless the service code also changed.
- **Rollback:** Model rollback switches the MLflow aliases; service rollback deploys a previous image tag.

The project therefore uses **Infrastructure as Code for initial infrastructure provisioning**, while subsequent application deployments are deliberately performed manually. There is no automatic Continuous Deployment pipeline.

See [release and rollback instructions](docs/RELEASE_STRATEGY.md).

## Deployed application on AWS

The application is deployed on **AWS ECS Fargate** and exposes a web interface for online purchase-intention predictions.

### Web application

The interface allows users to enter browsing-session information, select predefined visitor profiles, and request a prediction from the deployed machine learning model.

![Deployed purchase-intention prediction interface](<Interface deploye in AWS cloud_1.png>)

### Prediction example

The following screenshot illustrates a prediction returned by the deployed API. The model estimates a **95.7% purchase probability**, classified as "Achat probable".

![Purchase prediction result](<Interface deploye in AWS cloud_2.webp>)

### AWS ECS deployment status

The ECS service is active and uses Task Definition revision 3. The deployment completed successfully, with one running task and no pending tasks.

![AWS ECS service deployment status](<Ower ECS.webp>)

## Configuration and artifacts

- `params.yaml` — preprocessing, split, training, validation, gate, promotion, and monitoring settings.
- `dvc.yaml` / `dvc.lock` — stage definitions and reproducibility metadata.
- DVC remote — dataset and generated pipeline artifacts; access may require project-specific credentials.
- MLflow — experiment runs, logged models, and model registry aliases.
- `.env` — local MLflow credentials; do not commit it.
- `infrastructure/terraform/` — AWS ECS/Fargate infrastructure configuration.

## Repository map

```text
src/
  data/          validation, cleaning, train/test split
  features/      scikit-learn preprocessing pipeline
  models/        training, evaluation, quality gate, promotion, rollback
  api/           FastAPI prediction service
  monitoring/    drift, API probe, simulated feedback loop
tests/            focused tests for API, gates, preprocessing, and monitoring
data/             DVC pointers for raw and generated datasets
reports/          metrics, decisions, and monitoring reports
evidence/         accepted/rejected gate and lifecycle examples
docs/             data dictionary, evidence matrix, release strategy
infrastructure/   Terraform for AWS deployment
.github/          CI and GHCR publishing workflows
frontend/         web interface served by the API
```

## Known limitations

- Monitoring traffic and feedback outcomes are simulated; no continuous live-traffic ingestion is configured.
- Model promotion, ECS deployment, and rollback are intentionally manual. There is no canary rollout or automatic retraining.
- CI runs tests but not `dvc repro`, which requires access to the DVC data remote.
- Terraform uses the default local state backend unless configured otherwise outside this repository.
- The deployed application uses a public IP address that may change when ECS tasks are replaced.
- See [EVIDENCE.md](docs/EVIDENCE.md) for the requirement-to-proof map and [DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md) for feature definitions and caveats.
