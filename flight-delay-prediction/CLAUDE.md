# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

Binary classification of US domestic flight arrival delays (2015 DOT dataset, ~5.8M flights). A flight is "delayed" when `ARRIVAL_DELAY >= 15` minutes (~12.7% positive class). There is no package or script code: all logic lives in Jupyter notebooks, and there are no tests, linters, or build steps.

- `notebooks/main.ipynb`: the full pipeline (load, validate, clean, EDA, feature engineering, model selection, threshold tuning, final test, artifact export). This is the notebook that matters.
- `notebooks/Dev.ipynb`: a mostly empty scratch notebook.

## Environment

A Windows virtualenv named `MLENV/` sits in the project root (Python 3.13; dependencies pinned in `requirements.txt`, including pandas 3.x, scikit-learn 1.9, LightGBM, SHAP).

```powershell
.\MLENV\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter lab                      # or open the notebooks in VS Code with the MLENV kernel
```

To run the notebook headless: `MLENV\Scripts\jupyter nbconvert --to notebook --execute notebooks/main.ipynb --inplace`. The model-selection loop alone takes about 30 minutes, and loading `flights.csv` needs several GB of RAM.

Notebooks resolve paths through `PROJECT_ROOT` (the parent of the cwd when the cwd is `notebooks/`), so they work when launched from either the project root or `notebooks/`.

## Data (`data/`)

- `flights.csv` (~590 MB, tracked in git), `airlines.csv`, `airports.csv`: the Kaggle 2015 flight-delay dataset.
- **Known data quirk:** in October 2015, `ORIGIN_AIRPORT` and `DESTINATION_AIRPORT` hold numeric BTS airport IDs (e.g. `12478`) instead of IATA codes. To fix this, the notebook builds `airport_mapping_2015.csv` from the raw BTS October 2015 on-time file (`bts_october_2015/` / `.zip`), maps the IDs to IATA codes, and writes the result to `ORIGIN_AIRPORT_CLEAN` and `DESTINATION_AIRPORT_CLEAN`. Downstream code must use the `*_CLEAN` columns. The notebook asserts that the row count stays at 5,819,079 and that no numeric codes remain.
- Read airport and airline columns as `dtype="string"` so that the numeric IDs are not parsed as ints.

## Modeling pipeline (main.ipynb)

1. **Row filter:** keep only completed flights (`CANCELLED == 0`, `DIVERTED == 0`, `ARRIVAL_DELAY` not null).
2. **Features:** MONTH, DAY, DAY_OF_WEEK, AIRLINE, ORIGIN/DESTINATION_AIRPORT_CLEAN, DEPARTURE_HOUR, and DEPARTURE_MINUTE (derived from the HHMM `SCHEDULED_DEPARTURE`), plus SCHEDULED_TIME and DISTANCE. Only schedule-time information is used. Do not add post-departure columns (DEPARTURE_DELAY, TAXI_OUT, the *_DELAY breakdowns, etc.), because they leak the target.
3. **Chronological split, not random:** train on months 1–8, validate on 9–10, test on 11–12. Assertions check that the three sets don't overlap.
4. **Preprocessing:** a `ColumnTransformer` with median imputation and `StandardScaler` for numeric columns, and most-frequent imputation and `OneHotEncoder(handle_unknown="ignore")` for categorical columns (AIRLINE, airports, DAY_OF_WEEK). It is fit once on the training set (`shared_preprocessor`), and the output is cast to float32 CSR before any model sees it.
5. **Model selection:** the candidates are Dummy, LogisticRegression (plain and `class_weight="balanced"`), and DecisionTree / RandomForest / LightGBM over a `max_depth` grid, all with class balancing. They are ranked by **validation Average Precision**, the primary metric, chosen because of the class imbalance. `N_JOBS = 2` and `RANDOM_STATE = 42`.
6. **Threshold:** the decision threshold that maximizes F1 on the validation PR curve is applied to the test set.
7. **Artifacts (`artifacts/`):** `best_flight_delay_model.joblib` is a dict with the keys `pipeline` (preprocessor + classifier), `model_name`, `threshold`, `features`, `validation_ap`, and `test_scores`. Use `threshold` rather than the default 0.5 at inference time. The notebook also writes `model_leaderboard.csv`, `best_models_by_algorithm.csv`, and `final_test_scores.csv`.

The current best model is `RandomForest_depth_15` (validation AP ≈ 0.18, test ROC-AUC ≈ 0.60). The cells after the artifact export (cyclical hour features, ROUTE, IS_WEEKEND, feature importances) are exploratory; their new features are not yet part of the trained pipeline.
