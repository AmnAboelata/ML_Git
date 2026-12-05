# Flight Delay Prediction

A machine learning project that predicts whether a US domestic flight will arrive **15 minutes or more late**, using only information known at schedule time (airline, airports, date, departure time, distance).

It uses the 2015 US Department of Transportation flight dataset: about 5.8 million flights, of which about 12.7% are delayed.

## Project structure

```
flight-delay-prediction/
├── notebooks/
│   └── main.ipynb            # The full pipeline, from loading the data to exporting the model
├── data/
│   ├── airlines.csv          # Airline codes and names
│   ├── airports.csv          # Airport codes, names and locations
│   ├── airport_mapping_2015.csv  # BTS airport ID -> IATA code mapping (built by the notebook)
│   ├── flights.csv           # Main dataset (not in git, see "Get the data")
│   └── processed/            # Validation outputs written by the notebook
├── artifacts/
│   ├── model_leaderboard.csv         # Validation scores of every model tried
│   ├── best_models_by_algorithm.csv  # Best configuration of each algorithm
│   ├── final_test_scores.csv         # Scores of the chosen model on the test set
│   └── best_flight_delay_model.joblib  # Trained model (not in git)
└── requirements.txt          # Pinned Python dependencies
```

## Steps

The whole workflow runs in [notebooks/main.ipynb](flight-delay-prediction/notebooks/main.ipynb):

1. **Load the data.** Read `flights.csv`, `airlines.csv` and `airports.csv`. Airport and airline columns are read as text so that codes are not turned into numbers.
2. **Validate and clean.** In October 2015 the dataset stores numeric BTS airport IDs (for example `12478`) instead of IATA codes (for example `JFK`). The notebook builds `airport_mapping_2015.csv` from the raw BTS October 2015 file, converts the IDs to IATA codes, and stores the result in `ORIGIN_AIRPORT_CLEAN` and `DESTINATION_AIRPORT_CLEAN`. It checks that no rows are lost (5,819,079 rows) and that no numeric codes remain.
3. **Explore the data (EDA).** Look at delay rates by airline, airport, month, day of the week and hour of departure.
4. **Filter rows.** Keep only completed flights: not cancelled, not diverted, and with a known arrival delay.
5. **Build features.** Month, day, day of the week, airline, origin and destination airports, departure hour and minute, scheduled flight time and distance. Columns only known after departure (such as departure delay or taxi time) are left out, because they would reveal the answer.
6. **Split by time.** Train on January–August, validate on September–October, and test on November–December. This mimics predicting future flights from past ones.
7. **Preprocess.** Fill missing values, scale the numeric columns, and one-hot encode the categorical columns. The preprocessing is fitted on the training set only.
8. **Select a model.** Compare a baseline (Dummy), Logistic Regression, Decision Tree, Random Forest and LightGBM over several tree depths, using class balancing because delays are rare. Models are ranked by **Average Precision** on the validation set.
9. **Tune the decision threshold.** Choose the probability cut-off that gives the best F1 score on the validation set, instead of the default 0.5.
10. **Test and save.** Score the chosen model once on the test set and save the model, threshold and results to `artifacts/`.

## Results

The best model is a **Random Forest with a maximum depth of 15**.

Validation Average Precision: **0.181**. Scores on the test set (November–December), using the tuned threshold:

| Metric | Test |
|---|---|
| Average Precision | 0.232 |
| ROC-AUC | 0.596 |
| Recall | 0.593 |
| Precision | 0.230 |
| F1 | 0.331 |
| Accuracy | 0.570 |

A model that always predicts "not delayed" gets an Average Precision of 0.127 on the validation set, so the model does better than chance, but schedule information alone predicts delays only weakly. Weather, traffic and the delay of the previous flight are not available at schedule time.

## How to run it

### 1. Set up the environment

Requires Python 3.13 on Windows (PowerShell):

```powershell
cd flight-delay-prediction
python -m venv MLENV
.\MLENV\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Get the data

The large files are not stored in git. Download them into `flight-delay-prediction/data/`:

- `flights.csv` (about 590 MB) from the Kaggle dataset **"2015 Flight Delays and Cancellations"** (US DOT).
- The BTS **On-Time Performance** file for **October 2015** from the Bureau of Transportation Statistics, saved as `bts_october_2015.zip` (and extracted into `bts_october_2015/`). It is used to map the October airport IDs to IATA codes.

`airlines.csv`, `airports.csv` and `airport_mapping_2015.csv` are already in the repository.

### 3. Run the notebook

Open the notebook in Jupyter Lab or in VS Code with the `MLENV` kernel:

```powershell
jupyter lab
```

Or run it from start to finish without opening it:

```powershell
jupyter nbconvert --to notebook --execute notebooks/main.ipynb --inplace
```

Model selection takes about 30 minutes, and loading `flights.csv` needs several GB of RAM.

### 4. Use the trained model

```python
import joblib
import pandas as pd

bundle = joblib.load("artifacts/best_flight_delay_model.joblib")
pipeline = bundle["pipeline"]      # preprocessing + classifier
threshold = bundle["threshold"]    # use this instead of 0.5
features = bundle["features"]

# new_flights: a DataFrame with the columns listed in `features`
proba = pipeline.predict_proba(new_flights[features])[:, 1]
is_delayed = proba >= threshold
```

## Next steps

- Add the features explored at the end of the notebook (cyclical hour encoding, route, weekend flag) to the trained pipeline.
- Add historical delay rates per airport, airline and route.
- Bring in weather data.
