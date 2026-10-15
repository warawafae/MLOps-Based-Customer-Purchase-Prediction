# Project Status: Online Purchase Intention Prediction (MLOps Pipeline)

**Last updated:** 2026-10-15

## 1. Summary

**Goal:** predict whether an online shopping session ends in a purchase (`Revenue`) and deliver the model through a reproducible MLOps pipeline.

**Repository:** https://github.com/warawafae/MLOps-Based-Customer-Purchase-Prediction

**Dataset:** UCI Online Shoppers Purchasing Intention (`data/raw/online_shoppers.csv`).

**Where we are:** data preparation, split, training, evaluation, DVC pipeline, MLflow tracking and the MLflow Model Registry are done. Next: FastAPI service, Docker, CI/CD. Random Forest, cross-validation and threshold tuning are planned and deferred.

| Component | Status |
|---|---|
| Cleaning, preprocessing, tests | Done |
| Stratified train/test split | Done |
| Logistic Regression training and evaluation | Done |
| DVC pipeline (`prepare → split → train → evaluate`) | Done, `dvc repro` validated end to end |
| MLflow experiment tracking | Done |
| MLflow Model Registry (`champion` alias) | Done |
| Makefile targets for train, evaluate, register, MLflow UI | Done |
| Random Forest (second model, trained together with Logistic Regression) | Planned |
| Cross-validation and decision-threshold tuning | Planned, deferred |
| EDA notebook | Remaining |
| FastAPI prediction service | Remaining (next) |
| Docker packaging | Remaining |
| CI/CD with GitHub Actions | Remaining |

## 2. Data

| Property | Value |
|---|---|
| Raw dataset | 12,330 rows × 18 columns |
| Missing values | 0 |
| Exact duplicate rows | 125 (removed in cleaning) |
| Clean dataset | 12,205 rows × 18 columns |
| Target | `Revenue` (1 = purchase) |
| Positive class | About 15.6% of sessions, so the data is imbalanced (majority class about 84.4%) |

## 3. Data preparation

| Step | File | Description |
|---|---|---|
| Cleaning | `src/data/prepare.py` | Removes the 125 duplicates, converts `Weekend` and `Revenue` from True/False to 1/0. Learns nothing from the data, so it is safe before the split. Output: `data/processed/clean.csv` |
| Configuration | `params.yaml` | `preprocessing` (column groups, target) and `split` (`test_size`, `random_state`) |
| Preprocessor | `src/features/preprocessing.py` | `build_preprocessor()` returns an **unfitted** `ColumnTransformer` built from `params.yaml`. Produces 58 numeric columns on the clean data |
| Tests | `tests/test_prepare.py`, `tests/test_preprocessing.py` | 8 tests: 3 for cleaning, 5 for the preprocessor (no NaN, column count, scaling, single-row width, unseen category) |

### Preprocessing decisions

| Feature group | Transformation | Reason |
|---|---|---|
| `Administrative_Duration`, `Informational_Duration`, `ProductRelated`, `ProductRelated_Duration`, `PageValues` | `log1p` then `StandardScaler` | Strong skew (4.3 to 7.5) and many zeros (`PageValues` is 0 in about 78% of sessions); `log1p` handles zeros and helps Logistic Regression |
| `Administrative`, `Informational`, `BounceRates`, `ExitRates`, `SpecialDay` | `StandardScaler` | Comparable scales |
| `Month`, `VisitorType`, `OperatingSystems`, `Browser`, `Region`, `TrafficType` | One-hot encoding | The integer columns are category labels, not quantities (browser 4 is not "twice" browser 2) |
| `Weekend` | Passthrough | Already 0/1 |

- **All rows are kept**, including extreme sessions: minimums are 0, no impossible values, and long sessions are real engaged visitors.
- **Rare categories** (frequency under 1%) are grouped into one "infrequent" column, and **unseen values do not crash** (`handle_unknown="infrequent_if_exist"`). This matters for the API: January and April never appear in this dataset.
- **Encoding and scaling live inside the preprocessor**, not in `clean.csv`, so training and the API apply exactly the same transformation.

### Leakage rule

Anything that learns from the data (scaling, category vocabulary, SMOTE) is fitted on the **training set only**. That is why the split comes after cleaning and before the preprocessor is fitted. The preprocessor is fitted inside the pipeline, on `X_train`.

## 4. Train/test split

**Implementation:** `src/data/split.py` (`train_test_split` with `stratify=y`).

```yaml
split:
  test_size: 0.2
  random_state: 42
```

| Dataset | Rows | Features | Purchase rate |
|---|---:|---:|---:|
| Clean dataset | 12,205 | 17 + target | about 15.6% |
| Train (`X_train`, `y_train`) | 9,764 | 17 | 15.63% |
| Test (`X_test`, `y_test`) | 2,441 | 17 | 15.65% |

Outputs: `data/split/X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv` (managed by DVC, not committed to Git).

## 5. Model training

**Implementation:** `src/models/train.py`

One model for now: **Logistic Regression**. Random Forest will be added later and both models trained in the same run, with the same preprocessor and the same split.

Why Logistic Regression: binary target, fast on tabular data, gives probabilities, interpretable coefficients, works well with scaled and one-hot features.

```text
X_train / y_train
        |
        v
+----------------------------------+
| scikit-learn Pipeline            |
| 1. "preprocessor"                |
|    log1p + scaling, scaling,     |
|    one-hot, binary passthrough   |
| 2. "model": LogisticRegression   |
|    max_iter=1000                 |
|    class_weight="balanced"       |
|    random_state=42               |
+----------------------------------+
        |
        v
models/logistic_regression_pipeline.joblib
```

`class_weight="balanced"` gives more weight to the minority (purchase) class. It raises recall and lowers precision.

The whole fitted pipeline is saved as one artifact, so predictions use the same transformations as training, and the artifact can be reused directly by the API.

## 6. Model evaluation

**Implementation:** `src/models/evaluate.py`. It loads the saved pipeline, predicts on the held-out test set, writes `reports/metrics.json` and logs the same metrics to MLflow.

| Metric | Result |
|---|---:|
| Accuracy | 86.77% |
| Precision | 55.26% |
| Recall | 81.15% |
| F1-score | 65.75% |
| ROC-AUC | 92.58% |

```text
                 Predicted
               No Purchase  Purchase
Actual No Purchase    1808       251
Actual Purchase         72       310
```

| Term | Value |
|---|---:|
| True negatives | 1,808 |
| False positives | 251 |
| False negatives | 72 |
| True positives | 310 |

**Interpretation:** the model detects 81% of actual purchases (useful when finding interested customers is the priority), but 45% of predicted purchases are false positives. Accuracy alone is not enough because predicting "no purchase" for everyone already gives about 84%. F1 is the main comparison metric.

## 7. MLflow tracking and Model Registry

**Backend:** local SQLite (`mlflow.db`), artifacts in `mlruns/`. Both are excluded from Git via `.gitignore`. Experiment name: `purchase-intention`.

| Script | What it does with MLflow |
|---|---|
| `src/models/train.py` | Opens a run `logistic_regression`. Logs the hyperparameters, `model_type`, `n_train_rows`, `n_features`, and the fitted pipeline (`mlflow.sklearn.log_model`). Still saves the `.joblib` file so the DVC stage keeps working |
| `src/models/evaluate.py` | Finds the **latest run** of the experiment and logs into it: accuracy, precision, recall, `f1_score`, `roc_auc`, confusion matrix counts (`tn`, `fp`, `fn`, `tp`) and `metrics.json`. Params, model and metrics therefore end up in one run |
| `src/models/register.py` | Selects the run with the **highest `f1_score`**, compares it with the current `champion`, and registers a new version only if it is strictly better. Then sets the `champion` alias on it |

**Registry state:** `purchase-intention-model`, version 1, alias `champion` (F1 = 0.6575).

How the API will load it:

```python
mlflow.sklearn.load_model("models:/purchase-intention-model@champion")
```

When a better model is registered, the alias moves and the API code does not change. Aliases replace the deprecated Staging/Production stages.

### Things to know

- `evaluate.py` attaches to the latest run, so always run `train` before `evaluate` (`dvc repro` does this). Do not run another experiment script in between.
- `register.py` is not a DVC stage. It is run manually (`make register`) once a model is worth promoting.
- The champion is chosen on **test-set F1**, so the test set influences model selection and its score is slightly optimistic. Once cross-validation exists, select on `cv_f1_mean` and keep the test set for the final check.
- MLflow 3 stores models as their own entities (`m-...`), so `register.py` prints a harmless warning about a missing `model` artifact path on the run. The registered version points to the right pipeline.
- MLflow warns that `artifact_path` is deprecated. Optional fix: `mlflow.sklearn.log_model(pipeline, name="model")`.

## 8. Reproducible pipeline with DVC

```text
prepare → split → train → evaluate
```

| Stage | Main dependencies | Output |
|---|---|---|
| `prepare` | Raw CSV, `src/data/prepare.py` | `data/processed/clean.csv` |
| `split` | Clean CSV, `src/data/split.py`, `split.*` params | Four train/test CSV files |
| `train` | Train data, `train.py`, `preprocessing.py`, `params.yaml` | `models/logistic_regression_pipeline.joblib` |
| `evaluate` | Trained pipeline, test data, `evaluate.py` | `reports/metrics.json` |

Validation: `dvc repro` runs end to end and reports "Data and pipelines are up to date" when nothing changed.

**Git vs DVC:**

- **Git:** code, config, tests, docs, `dvc.yaml`, `dvc.lock`, `.dvc` files.
- **DVC:** the dataset and pipeline outputs.
- **Neither:** `mlruns/` and `mlflow.db` (ignored by Git).

The configured DVC remote is a local folder on one machine (`.dvc/config.local`), so `dvc push` and `dvc pull` do not work for the team yet. The raw CSV is shared as a file.

## 9. How to run

```bash
git clone https://github.com/warawafae/MLOps-Based-Customer-Purchase-Prediction
cd MLOps-Based-Customer-Purchase-Prediction
python3 -m venv .venv && source .venv/bin/activate
uv pip install -r requirements.txt

# put the raw CSV at data/raw/online_shoppers.csv
dvc repro            # prepare → split → train → evaluate
make test            # expect: 8 passed
make register        # register the best run as champion
make mlflow-ui       # open http://127.0.0.1:5000
```

| Make target | Command |
|---|---|
| `install` | `uv pip install -r requirements.txt` |
| `test` | `uv run pytest -q` |
| `prepare`, `split`, `train`, `evaluate` | `uv run python -m src.<module>` |
| `register` | `uv run python -m src.models.register` |
| `mlflow-ui` | `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db` |
| `dvc-repro`, `dvc-status`, `dvc-push`, `dvc-pull` | the matching `dvc` command |
| `clean` | removes `__pycache__` folders |

## 10. Project structure

```text
MLOps-Based-Customer-Purchase-Prediction/
├── data/
│   ├── raw/online_shoppers.csv(.dvc)
│   ├── processed/clean.csv
│   └── split/{X_train,X_test,y_train,y_test}.csv
├── docs/PROJECT_STATUS.md
├── models/logistic_regression_pipeline.joblib
├── reports/metrics.json
├── src/
│   ├── data/{prepare.py, split.py}
│   ├── features/preprocessing.py
│   └── models/{train.py, evaluate.py, register.py}
├── tests/{test_prepare.py, test_preprocessing.py}
├── params.yaml
├── dvc.yaml
├── dvc.lock
├── Makefile
├── requirements.txt
└── README.md
```

Not tracked by Git: `mlruns/`, `mlflow.db`, DVC-managed data and outputs.

## 11. Remaining work

**Next**

1. **FastAPI prediction service:** loads `models:/purchase-intention-model@champion`, returns the predicted class and the purchase probability.
2. **Docker packaging** of the API.
3. **CI/CD with GitHub Actions:** run tests, lint, build the image.

**Planned, deferred**

- **Random Forest** as a second model, trained together with Logistic Regression. Needs a `models:` section in `params.yaml` and one MLflow run per model.
- **Stratified 5-fold cross-validation** on the training set, logged to MLflow, then used to pick the champion instead of test F1.
- **Decision-threshold tuning:** choose the threshold on out-of-fold training predictions, then check once on the test set. This targets the precision (55%) versus recall (81%) trade-off.

**Housekeeping**

- EDA notebook in `notebooks/` (required by the course brief; it also justifies the preprocessing choices).
- `data/processed/online_shoppers.csv.dvc` (12,330 × 29, already encoded) is not used by any DVC stage. Verify that no code reads it, then remove it to avoid training on leaked, pre-encoded data by mistake.
- Decide on a shared DVC remote (Google Drive, DagsHub or S3) so `dvc pull` works for the team.
- Add tests for the training and evaluation scripts.
