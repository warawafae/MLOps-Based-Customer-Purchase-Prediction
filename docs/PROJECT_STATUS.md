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

| Part | Owner | Content |
|---|---|---|
| Cleaning, decisions, preprocessor recipe, DVC `prepare` stage, tests | Done (data preparation) | As described above |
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
pytest -q        # expect: 8 passed
```

The DVC remote currently configured is a **local folder on one machine** (kept in `.dvc/config.local`, not shared), so the raw CSV is shared as a file. DVC checks that it matches the fingerprint stored in Git.

## 6. Still open

- [ ] EDA notebook in `notebooks/` with the key insights (required by the course brief; it also justifies the choices above)
- [ ] Add `dvc` and `pyyaml` to `requirements.txt` (and check the file for a glued line at the end)
- [ ] Decide on a shared DVC remote (Google Drive, DagsHub, S3) if the team wants `dvc pull` to work
- [ ] Everything after the split: training, evaluation, MLflow tracking and Model Registry, API, Docker, CI/CD with GitHub Actions
