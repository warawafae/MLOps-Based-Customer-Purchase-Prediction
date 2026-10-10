# Project Status: Data Preparation Part

Online Purchase Intention Prediction (MLOps pipeline)

## 1. Project and data

**Goal:** predict whether an online shopping session ends in a purchase (`Revenue`), and deliver the model through a reproducible MLOps pipeline. Models to compare: Logistic Regression and Random Forest.

**Repository:** https://github.com/warawafae/MLOps-Based-Customer-Purchase-Prediction

**Dataset:** Online Shoppers Purchasing Intention (UCI). Raw file: `data/raw/online_shoppers.csv`.

| Property | Value |
|---|---|
| Raw size | 12,330 rows x 18 columns |
| Missing values | 0 |
| Exact duplicate rows | 125 (removed in the cleaning step) |
| Clean size | 12,205 rows x 18 columns |
| Target | `Revenue` (True = purchase). About 15.6% positive after cleaning, so the data is imbalanced |

## 2. What is done (data preparation)

| Step | File | What it does |
|---|---|---|
| Cleaning | `src/data/prepare.py` (`clean_data`) | Removes the 125 duplicates and turns `Weekend` and `Revenue` from True/False into 1/0. Learns nothing from the data, so it is safe before the split. Output: `data/processed/clean.csv` |
| Decisions | `params.yaml` (section `preprocessing`) | Lists the column groups: which columns get `log1p` + scaling, which get scaling only, which are categories, which are already binary, and the target name |
| Preprocessor | `src/features/preprocessing.py` (`build_preprocessor`) | Returns an **unfitted** scikit-learn `ColumnTransformer` built from `params.yaml`. Produces 58 numeric columns on the clean data |
| DVC | `dvc.yaml`, `dvc.lock` | Stage `prepare`: raw CSV + `prepare.py` -> `clean.csv`. `dvc repro` skips it when nothing changed. The raw CSV is tracked with DVC (`.dvc` file in Git, data outside Git) |
| Tests | `tests/test_prepare.py`, `tests/test_preprocessing.py`, `pytest.ini` | 8 passing tests: 3 for `clean_data`, 5 for `build_preprocessor` (no NaN, column count, scaling, single-row width, unseen category) |

## 3. Decisions and why

- **Keep all rows, including extreme sessions.** Durations have skewness between 4.3 and 7.5, but the minimums are 0 and there are no impossible values: long sessions are real engaged visitors.
- **`log1p` on the skewed columns, then scaling:** `Administrative_Duration`, `Informational_Duration`, `ProductRelated`, `ProductRelated_Duration`, `PageValues`. `log1p` handles zeros (`PageValues` is 0 in about 78% of sessions) and helps Logistic Regression, which is sensitive to scale and extremes.
- **Scaling only:** `Administrative`, `Informational`, `BounceRates`, `ExitRates`, `SpecialDay`.
- **One-hot encoding:** `Month`, `VisitorType`, plus `OperatingSystems`, `Browser`, `Region` and `TrafficType`. These four are integer codes that only label categories (browser 4 is not "twice" browser 2).
- **Rare categories grouped** (frequency under 1%) into one "infrequent" column, and **unseen values do not crash** (all zeros or infrequent). This matters for the API: January and April never appear in this dataset.
- **`Weekend`** is already 0/1 and left as is.
- **Encoding and scaling live inside the preprocessor, not in `clean.csv`**, so the exact same transformation is applied during training and in the API.

## 4. Hand-off: who does what

**Leakage rule:** anything that learns from the data (scaling, imputing, the category list, SMOTE) must be fitted on the **training set only**. That is why the split comes after cleaning and before fitting the preprocessor.

| Part | Owner | Content | Output |
|---|---|---|---|
| Cleaning, decisions, preprocessor recipe, DVC `prepare` stage, tests | Done (data preparation) | As described above |MLOps-Based-Customer-Purchase-Prediction\data\processed\clean.csv |
| Stratified train/test split | Teammate | Stratify on `Revenue`, fixed seed. Put `test_size` and `seed` in a new `split:` section of `params.yaml` |
| Fit the preprocessor | Teammate | On the train set only, ideally inside a scikit-learn `Pipeline` together with the model |
| Class imbalance | Teammate | `class_weight`, or SMOTE applied on the train set only |
| Modeling and comparison | Both | Logistic Regression vs Random Forest: accuracy, precision, recall, F1, AUC-ROC, confusion matrix. F1 recommended as main metric |

**Contract:** read `data/processed/clean.csv` (`Revenue` is 0/1, no duplicates). Please do not edit the `preprocessing:` section of `params.yaml` without telling the other person.

## 5. How to run it

```bash
git clone https://github.com/warawafae/MLOps-Based-Customer-Purchase-Prediction
cd MLOps-Based-Customer-Purchase-Prediction
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install dvc pyyaml pytest    # if not yet listed in requirements.txt

# put the raw CSV (sent separately) at data/raw/online_shoppers.csv
dvc repro        # creates data/processed/clean.csv
make test       # expect: 8 passed
```

The DVC remote currently configured is a **local folder on one machine** (kept in `.dvc/config.local`, not shared), so the raw CSV is shared as a file. DVC checks that it matches the fingerprint stored in Git.

## 6. Still open

- [ ] EDA notebook in `notebooks/` with the key insights (required by the course brief; it also justifies the choices above)
- [ ] Add `dvc` and `pyyaml` to `requirements.txt` (and check the file for a glued line at the end)
- [ ] Decide on a shared DVC remote (Google Drive, DagsHub, S3) if the team wants `dvc pull` to work
- [ ] Everything after the split: training, evaluation, MLflow tracking and Model Registry, API, Docker, CI/CD with GitHub Actions
# Project Status: Data Preparation, Training and Evaluation

**Online Purchase Intention Prediction — MLOps Pipeline**

## 1. Project and Data

**Goal:** Predict whether an online shopping session ends in a purchase (`Revenue`) and deliver the model through a reproducible MLOps pipeline.

**Repository:** [MLOps-Based-Customer-Purchase-Prediction](https://github.com/warawafae/MLOps-Based-Customer-Purchase-Prediction)

**Dataset:** UCI Online Shoppers Purchasing Intention.

Raw dataset: `data/raw/online_shoppers.csv`

| Property | Value |
|---|---|
| Raw dataset | 12,330 rows × 18 columns |
| Missing values | 0 |
| Exact duplicate rows | 125 removed |
| Clean dataset | 12,205 rows × 18 columns |
| Target | `Revenue` |
| Positive class | Approximately 15.6% of sessions result in a purchase |

The dataset is imbalanced because most online shopping sessions do not result in a purchase.

## 2. Data Preparation

| Step | File | Description |
|---|---|---|
| Cleaning | `src/data/prepare.py` | Removes duplicate rows and converts `Weekend` and `Revenue` from Boolean values to 0/1. |
| Configuration | `params.yaml` | Defines the target, preprocessing column groups and train/test split parameters. |
| Preprocessor | `src/features/preprocessing.py` | Builds an unfitted scikit-learn `ColumnTransformer` from the configuration. |
| DVC | `dvc.yaml`, `dvc.lock` | Defines the data preparation pipeline and its dependencies and outputs. |
| Tests | `tests/test_prepare.py`, `tests/test_preprocessing.py` | Eight tests previously passed: three for cleaning and five for preprocessing. |

**Output:** `data/processed/clean.csv`

The cleaning stage removes duplicates but does not learn statistical parameters from the dataset. It is therefore safe to execute before splitting the data.

## 3. Preprocessing Strategy

The preprocessing transformations are defined in `params.yaml` and implemented in `src/features/preprocessing.py`.

| Feature group | Transformation | Reason |
|---|---|---|
| `Administrative_Duration`, `Informational_Duration`, `ProductRelated`, `ProductRelated_Duration`, `PageValues` | `log1p` followed by `StandardScaler` | Reduces the impact of skewed distributions and scales the features. |
| `Administrative`, `Informational`, `BounceRates`, `ExitRates`, `SpecialDay` | `StandardScaler` | Places numerical features on comparable scales. |
| `Month`, `VisitorType`, `OperatingSystems`, `Browser`, `Region`, `TrafficType` | One-Hot Encoding | Represents categorical values without treating category codes as continuous quantities. |
| `Weekend` | Passthrough | The column is already binary, with values 0 and 1. |

Rare categories are grouped using a minimum frequency of 1%, and `OneHotEncoder` is configured to handle unseen categories.

The preprocessor produces 58 numerical features on the complete cleaned dataset.

**Important:** The preprocessor is not fitted during cleaning. Its learned scaling parameters and category vocabulary are fitted on the training set only, preventing data leakage from the test set.

## 4. Train/Test Split

**Implementation:** `src/data/split.py`

The cleaned dataset is split into two subsets:

```text
data/processed/clean.csv
          |
          v
    Stratified Split
          |
     +----+----+
     |         |
     v         v
  80% Train  20% Test
     |         |
     v         v
 X_train     X_test
 y_train     y_test
```

### 4.1. Why do we split the dataset?

The objective is to train the model on one subset and evaluate its generalization on data it has never seen during training.

- **Training set (80%):** Used to fit the preprocessing transformations and train the Logistic Regression model.
- **Test set (20%):** Reserved for the final evaluation of the trained pipeline.

The split uses stratification on `Revenue` to preserve approximately the same purchase/non-purchase proportions in both subsets.

The random seed is set to 42 to make the split reproducible.

### 4.2. Configuration

The split parameters are defined in `params.yaml`:

```yaml
split:
  test_size: 0.2
  random_state: 42
```

### 4.3. Implementation

The `split_data()` function separates the features and target:

- **X:** The 17 input features used to predict whether a purchase occurs.
- **y:** The target variable, `Revenue`, encoded as 0 or 1.

The implementation uses `train_test_split()` with `stratify=y`.

### 4.4. Split results

| Dataset | Rows | Features |
|---|---:|---:|
| Clean dataset | 12,205 | 17 input features + target |
| Training set (`X_train`) | 9,764 | 17 |
| Test set (`X_test`) | 2,441 | 17 |

The purchase rate is approximately 15.63% in the training set and 15.65% in the test set.

### 4.5. Generated files

```text
data/
├── processed/
│   └── clean.csv
└── split/
    ├── X_train.csv
    ├── X_test.csv
    ├── y_train.csv
    └── y_test.csv
```

These split files are intermediate pipeline outputs and should be managed through DVC rather than committed as raw CSV files to Git.

## 5. Model Training

**Implementation:** `src/models/train.py`

The project uses **one classification algorithm: Logistic Regression**. The objective is not to compare several algorithms but to build and evaluate a single reproducible model.

### 5.1. Why Logistic Regression?

Logistic Regression is suitable for this binary classification problem because:

- The target has two classes: purchase and no purchase.
- It is efficient to train on tabular data.
- It provides purchase probabilities.
- Its coefficients can help interpret relationships between features and predictions.
- It works well with scaled numerical features and one-hot-encoded categorical features.

### 5.2. Training pipeline

The preprocessing transformations and classifier are combined in one scikit-learn `Pipeline`.

```text
X_train / y_train
        |
        v
+----------------------------------+
| scikit-learn Pipeline            |
|                                  |
| 1. Preprocessing                 |
|    - log1p + scaling             |
|    - numerical scaling           |
|    - One-Hot Encoding             |
|    - binary columns passthrough  |
|                                  |
| 2. Logistic Regression           |
|    - max_iter = 1000              |
|    - class_weight = balanced      |
|    - random_state = 42            |
+----------------------------------+
        |
        v
Fitted Pipeline
        |
        v
models/logistic_regression_pipeline.joblib
```

### 5.3. Class imbalance

The model uses:

```python
LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42,
)
```

The `class_weight="balanced"` option assigns greater weight to the minority purchase class during training. This encourages the model to detect purchases instead of predominantly predicting the majority no-purchase class.

This choice can improve recall, although it may also increase false positives and reduce precision.

### 5.4. Why use a single pipeline?

The complete fitted pipeline is saved as one artifact:

`models/logistic_regression_pipeline.joblib`

It contains both the fitted preprocessor and the trained classifier. This ensures that future predictions use the same transformations as training and makes it easier to reuse the artifact in a prediction API.

### 5.5. Training command

```bash
uv run python -m src.models.train
```

**Observed result:**

```text
X_train shape: (9764, 17)
y_train shape: (9764,)
Training completed successfully.
Model saved to: models/logistic_regression_pipeline.joblib
```

## 6. Model Evaluation

**Implementation:** `src/models/evaluate.py`

After training, the saved pipeline is loaded and evaluated on `X_test` and `y_test`. The test set is not used to fit the preprocessing transformations or train the classifier.

### 6.1. Evaluation workflow

```text
Fitted Pipeline
      |
      v
X_test / y_test
      |
      v
Predictions + Purchase Probabilities
      |
      v
Evaluation Metrics
      |
      v
reports/metrics.json
```

### 6.2. Evaluation command

```bash
uv run python -m src.models.evaluate
```

### 6.3. Results

| Metric | Result | Interpretation |
|---|---:|---|
| Accuracy | **86.77%** | Percentage of all sessions classified correctly. |
| Precision | **55.26%** | Of sessions predicted as purchases, approximately 55% actually resulted in purchases. |
| Recall | **81.15%** | The model detected approximately 81% of actual purchases. |
| F1-score | **65.75%** | Harmonic mean of precision and recall. |
| ROC-AUC | **92.58%** | Strong ability to rank purchase sessions above non-purchase sessions across classification thresholds. |

These results correspond to the held-out test set of 2,441 sessions.

### 6.4. Confusion matrix

```text
                 Predicted
               No Purchase  Purchase

Actual No Purchase    1808       251
Actual Purchase         72       310
```

Using the conventional layout `[[TN, FP], [FN, TP]]`:

| Term | Value | Meaning |
|---|---:|---|
| True Negatives (TN) | 1,808 | Non-purchase sessions correctly classified. |
| False Positives (FP) | 251 | Sessions predicted as purchases that did not result in purchases. |
| False Negatives (FN) | 72 | Actual purchases missed by the model. |
| True Positives (TP) | 310 | Actual purchases correctly detected. |

### 6.5. Classification report

```text
              precision    recall  f1-score   support

 No Purchase       0.96      0.88      0.92      2059
    Purchase       0.55      0.81      0.66       382

    accuracy                           0.87      2441
   macro avg       0.76      0.84      0.79      2441
weighted avg       0.90      0.87      0.88      2441
```

### 6.6. Interpretation

The model achieves an accuracy of 86.77% and a ROC-AUC of 92.58%. Its recall of 81.15% means that it detects most actual purchases, which is valuable when identifying potentially interested customers is a priority.

However, the precision of 55.26% indicates that a substantial proportion of predicted purchases are false positives. This is an important trade-off associated with handling the imbalanced dataset using balanced class weights.

Accuracy alone is not sufficient to assess this model because the majority class represents approximately 84.4% of the dataset. Recall, precision, F1-score and ROC-AUC provide additional insight into its performance.

### 6.7. Metrics output

The evaluation script saves the results to:

`reports/metrics.json`

The file contains:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrix

This makes the results available for later reporting, automated evaluation and MLOps tracking.

## 7. Current Project Structure

```text
MLOps-Based-Customer-Purchase-Prediction/
├── data/
│   ├── raw/
│   │   └── online_shoppers.csv.dvc
│   ├── processed/
│   │   ├── clean.csv
│   │   └── online_shoppers.csv.dvc
│   └── split/
│       ├── X_train.csv
│       ├── X_test.csv
│       ├── y_train.csv
│       └── y_test.csv
├── docs/
│   └── PROJECT_STATUS.md
├── models/
│   └── logistic_regression_pipeline.joblib
├── reports/
│   └── metrics.json
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── prepare.py
│   │   └── split.py
│   ├── features/
│   │   ├── __init__.py
│   │   └── preprocessing.py
│   └── models/
│       ├── __init__.py
│       ├── train.py
│       └── evaluate.py
├── tests/
│   ├── test_prepare.py
│   └── test_preprocessing.py
├── params.yaml
├── dvc.yaml
├── dvc.lock
├── Makefile
├── requirements.txt
└── README.md
```

The exact files present locally may vary as development continues. Generated CSVs, model artifacts and metric outputs should be excluded from direct Git tracking when managed by DVC.

## 8. Reproducible Pipeline with DVC

The intended pipeline is:

```text
prepare → split → train → evaluate
```

| Stage | Main dependencies | Output |
|---|---|---|
| `prepare` | Raw CSV, `src/data/prepare.py` | `data/processed/clean.csv` |
| `split` | Clean CSV, split code and split parameters | Four train/test CSV files |
| `train` | Training data, preprocessing code, model code and configuration | `models/logistic_regression_pipeline.joblib` |
| `evaluate` | Trained pipeline and test data | `reports/metrics.json` |

The stages are declared in `dvc.yaml`. The `dvc.lock` file records the dependencies, parameters and output fingerprints associated with the executed pipeline.

### Useful commands

```bash
# Reproduce the pipeline
dvc repro

# Check pipeline status
dvc status

# Upload DVC-managed data and outputs
dvc push

# Retrieve DVC-managed data and outputs
dvc pull

# Run tests
make test
```

**Git and DVC have different responsibilities:**

- **Git:** Source code, configuration, tests, documentation, `dvc.yaml`, `dvc.lock` and `.dvc` metadata.
- **DVC:** Dataset files and other configured pipeline outputs stored in the DVC cache and remote.

The actual CSVs and model artifacts should not be pushed directly to GitHub when they are managed by DVC. The DVC remote must be accessible and correctly configured for team members to retrieve those files.

The complete four-stage pipeline should be validated with `dvc repro` before claiming that end-to-end reproduction is complete.

## 9. Current Status and Remaining Work

| Component | Status |
|---|---|
| Dataset cleaning | Completed |
| Preprocessing strategy | Implemented |
| Preprocessing tests | Previously passed |
| Stratified train/test split | Implemented and executed |
| Logistic Regression training | Executed successfully |
| Model evaluation | Executed successfully |
| Metrics JSON output | Generated successfully |
| DVC stages for split, training and evaluation | Declared; end-to-end reproduction still needs validation |
| Git/DVC data separation | Configuration being finalized |
| Exploratory Data Analysis notebook | Remaining |
| MLflow experiment tracking | Remaining |
| MLflow Model Registry | Remaining |
| FastAPI prediction service | Remaining |
| Docker packaging | Remaining |
| CI/CD with GitHub Actions | Remaining |

### Next steps

1. Validate the complete DVC pipeline using `dvc repro`.
2. Confirm that all required dependencies are declared in `requirements.txt`.
3. Verify that generated data, model artifacts and reports are excluded from direct Git tracking.
4. Create an EDA notebook documenting the dataset's main characteristics and class imbalance.
5. Add MLflow experiment tracking for parameters, metrics and the trained pipeline.
6. Develop a FastAPI endpoint that returns a predicted class and purchase probability.
7. Package the application with Docker.
8. Add CI/CD checks and automated tests with GitHub Actions.

