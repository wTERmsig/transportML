# NYC Taxi Fare Prediction

Predict the fare (tolls included) of a New York City yellow-cab trip from its pickup/dropoff coordinates, pickup time and passenger count.
This was the term project for **2101-565 Data Analytics & ML in Transportation Engineering** (Chulalongkorn, AY2025), reworked into a tested Python package.

> The brief ([`docs/project-brief.pdf`](docs/project-brief.pdf)) says distance alone gives an RMSE of **$5–8**. The task is to beat that with ML, using the eight required algorithm families.

## Results

<!-- RESULTS -->

## Quick start

```bash
cd assets/term-project-nyc-taxi
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,map]"          # macOS: XGBoost also needs `brew install libomp`

pytest                               # 37 tests, ~2 s
taxifare run                         # full pipeline on data/raw (~15 min on a laptop)
```

Try it in a few seconds on the committed sample:

```bash
taxifare run --train data/sample/train_sample.csv --test data/sample/test_sample.csv \
             --out /tmp/taxi-demo --folds 3 --tune-top 1 --n-iter 3
```

## CLI

| Command | What it does | Main outputs (in `--out`, default `artifacts/`) |
|---|---|---|
| `taxifare eda` | clean + feature engineering + figures + interactive map | `cleaning_report.csv`, `figures/eda.png`, `taxi_map.html` |
| `taxifare run` | clean → split → CV all models → tune top N → select → holdout score → refit on all → predict test | `cv_results.csv`, `tuning_results.csv`, `metrics.json`, `model.joblib`, `submission.csv`, `figures/*.png` |
| `taxifare predict` | score any CSV with a saved model | `submission.csv` (`key, fare_amount`) |

Useful flags for `run`: `--models XGBoost "Random Forest"` (subset), `--nrows 50000` (quick run), `--cv-rows` (CV/tuning sample size, default 100k), `--tune-top 0` (skip tuning), `--n-iter`, `--folds`, `--no-plots`. Run `taxifare run -h` for the full list.

## Pipeline

```
raw CSV ─► clean_train ─► add_features ─► 80/20 split ─┬─► 100k sample ─► 5-fold CV (10 models) ─► tune top 3 ─► select_best
                                                       │                                                              │
                                                       └─► holdout (never seen by CV/tuning) ◄─── fit on 80% ◄────────┘
                                                                                                   │
                                                          refit on 100% ─► model.joblib ─► test CSV (repair, never drop) ─► submission.csv
```

### Cleaning (training data only)

| Rule | Reason | Rows removed |
|---|---|---|
| drop missing target/coordinates | — | 3 |
| fare in [$2.50, $500] | $2.50 is the metered flag drop; negative fares are refunds or errors | 33 |
| coordinates inside the NYC + airports box, **after swapping lat/lon back where they were reversed** | GPS zeros and typos | 8,595 |
| passengers in [1, 6] | TLC legal limit; 0 is a logging error | 1,427 |
| straight-line trip ≥ 0.1 km | pickup = dropoff means the meter was not tracking a real trip | 6,797 |
| **total** | 417,999 → 401,144 rows (96.0% kept) | 16,855 |

Test rows are **never dropped**, because every key needs a prediction. Swapped coordinates are repaired, unrecoverable ones become NaN and are median-imputed inside the model pipeline, and `passenger_count` is clipped to [1, 6].

### Features

| Group | Features | Why |
|---|---|---|
| Spatial | `distance_km` (haversine), `delta_lat/lon`, `bearing_deg`, raw coordinates, distance of each end to Midtown | The meter charges by distance; direction and location separate Manhattan grid trips from highway trips |
| Time (NYC local) | `hour`, `day_of_week` (one-hot), `year_frac`, `is_weekend`, `is_rush_hour` (7–9, 16–19), `is_night` (20–06) | Peak and night surcharges; time spent in traffic is billed |
| Regulation | `after_fare_change` (≥ 2012-09-04) | The TLC fare increase. The median fare goes from $8.10 to $9.50 in the three months either side |
| Airports | `is_jfk`, `is_lga`, `is_ewr` (either end within 2 km) | JFK–Manhattan flat fare, Newark surcharge |

### Models

The algorithms required by the brief, all run with identical preprocessing and identical folds: linear, polynomial (d=2 on numeric features), Ridge, LASSO, kNN, linear SVM, decision tree, random forest and XGBoost. A **distance-only linear baseline** is included so the value of the features is measurable.

## Project layout

```
term-project-nyc-taxi/
├── src/taxifare/
│   ├── config.py      # paths and domain constants (bounds, airports, fare-change date)
│   ├── data.py        # load, repair_coordinates, clean_train, prepare_inference
│   ├── features.py    # haversine, bearing, add_features, feature lists
│   ├── models.py      # pipelines (impute/scale/one-hot + model), search spaces
│   ├── train.py       # CV comparison, randomized search, selection, evaluation
│   ├── plots.py       # report figures + folium map
│   └── cli.py         # `taxifare` entry point
├── tests/             # pytest: features, cleaning, model wiring, end-to-end CLI
├── data/
│   ├── raw/           # course-provided train (418k rows) / test (10k rows) CSVs
│   └── sample/        # 3,000 / 500-row samples for tests and quick demos
├── reports/           # committed results from the full run (figures, metrics, CV tables)
├── docs/project-brief.pdf
└── CHANGELOG.md       # v1 → v2: what was wrong and how it was fixed
```

## Testing

```bash
pytest                 # everything
pytest -m "not slow"   # unit tests only (skip the end-to-end CLI run)
ruff check src tests
```

| Test file | Covers |
|---|---|
| `test_features.py` | haversine (1° latitude ≈ 111.2 km), bearing compass points, UTC → New York hour, night window edges, fare-change flag, airport flags |
| `test_data.py` | swap repair, invalid → NaN, each cleaning rule, inference never drops rows, sample schema |
| `test_models.py` | every model fits/predicts with missing coordinates, preprocessing is inside the pipeline, search-space keys are valid, selection keeps defaults when tuning is worse |
| `test_cli.py` | `run` → all artifacts exist, one prediction per test row, `predict` reproduces `submission.csv` |

## Data

`data/raw/` holds the CSVs provided by the course: a subset of the Kaggle *New York City Taxi Fare Prediction* dataset, 2009–2015 trips. The test file has no `fare_amount`, so all reported scores come from the labelled holdout split. If you publish this repo, check the Kaggle competition data rules first. You may need to remove `data/raw/` and keep only `data/sample/`.

## Limitations

- Straight-line distance, not road distance. Bridges, tunnels and one-way streets are invisible to the model.
- No drop-off time, so speed or trip duration (suggested in the brief) cannot be derived.
- Tolls are inside the target but are not modelled explicitly. Large errors cluster on airport and inter-borough trips.
