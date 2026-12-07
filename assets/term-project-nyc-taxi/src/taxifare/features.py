"""Feature engineering. One function, applied identically to train and test."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

EARTH_RADIUS_KM = 6371.0

NUMERIC_FEATURES = [
    "distance_km",
    "delta_lat",
    "delta_lon",
    "bearing_deg",
    "pickup_longitude",
    "pickup_latitude",
    "dropoff_longitude",
    "dropoff_latitude",
    "pickup_to_midtown_km",
    "dropoff_to_midtown_km",
    "passenger_count",
    "year_frac",
]
CATEGORICAL_FEATURES = ["hour", "day_of_week"]
BINARY_FEATURES = [
    "is_weekend",
    "is_rush_hour",
    "is_night",
    "is_jfk",
    "is_lga",
    "is_ewr",
    "after_fare_change",
]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km. Works on scalars, arrays and Series; NaN in, NaN out."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def bearing_deg(lat1, lon1, lat2, lon2):
    """Initial compass bearing from point 1 to point 2, in [0, 360)."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    dlon = lon2 - lon1
    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    return (np.degrees(np.arctan2(x, y)) + 360) % 360


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    plat, plon = df["pickup_latitude"], df["pickup_longitude"]
    dlat, dlon = df["dropoff_latitude"], df["dropoff_longitude"]

    df["distance_km"] = haversine_km(plat, plon, dlat, dlon)
    df["delta_lat"] = dlat - plat
    df["delta_lon"] = dlon - plon
    df["bearing_deg"] = bearing_deg(plat, plon, dlat, dlon)
    df["pickup_to_midtown_km"] = haversine_km(plat, plon, *C.MIDTOWN)
    df["dropoff_to_midtown_km"] = haversine_km(dlat, dlon, *C.MIDTOWN)

    # Fares are set in local time; the raw timestamps are UTC.
    ts = df["pickup_datetime"].dt.tz_convert("America/New_York")
    df["hour"] = ts.dt.hour
    df["day_of_week"] = ts.dt.day_of_week
    df["year_frac"] = ts.dt.year + (ts.dt.day_of_year - 1) / 365.25
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_rush_hour"] = (df["hour"].between(7, 9) | df["hour"].between(16, 19)).astype(int)
    df["is_night"] = ((df["hour"] >= 20) | (df["hour"] < 6)).astype(int)
    fare_change = pd.Timestamp(C.FARE_CHANGE_DATE, tz="America/New_York")
    df["after_fare_change"] = (ts >= fare_change).astype(int)

    for name, (alat, alon) in C.AIRPORTS.items():
        near_pu = haversine_km(plat, plon, alat, alon) < C.AIRPORT_RADIUS_KM
        near_do = haversine_km(dlat, dlon, alat, alon) < C.AIRPORT_RADIUS_KM
        df[f"is_{name}"] = (near_pu | near_do).astype(int)

    return df
