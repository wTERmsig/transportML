"""Project-wide constants. Domain numbers are documented where they are defined."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_TRAIN = PROJECT_ROOT / "data" / "raw" / "train_taxi.csv"
RAW_TEST = PROJECT_ROOT / "data" / "raw" / "test_taxi.csv"
SAMPLE_TRAIN = PROJECT_ROOT / "data" / "sample" / "train_sample.csv"
SAMPLE_TEST = PROJECT_ROOT / "data" / "sample" / "test_sample.csv"
DEFAULT_OUT = PROJECT_ROOT / "artifacts"

RANDOM_STATE = 42
TARGET = "fare_amount"
ID_COL = "key"

# NYC metered fare starts at $2.50 (flag drop), so a lower fare is not a real trip.
MIN_FARE = 2.5
MAX_FARE = 500.0

# Bounding box that covers the five boroughs plus JFK, LGA and EWR airports.
LON_BOUNDS = (-74.30, -72.90)
LAT_BOUNDS = (40.50, 41.80)

PASSENGER_RANGE = (1, 6)
MIN_TRIP_KM = 0.1

AIRPORT_RADIUS_KM = 2.0
AIRPORTS = {
    "jfk": (40.6413, -73.7781),
    "lga": (40.7769, -73.8740),
    "ewr": (40.6895, -74.1745),
}
MIDTOWN = (40.7549, -73.9840)

# NYC TLC fare increase took effect on 2012-09-04 (per-distance rate and JFK flat fare rose).
FARE_CHANGE_DATE = "2012-09-04"

COORD_COLS = ["pickup_longitude", "pickup_latitude", "dropoff_longitude", "dropoff_latitude"]
RAW_COLS = [ID_COL, "pickup_datetime", *COORD_COLS, "passenger_count"]
