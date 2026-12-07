"""Loading and cleaning raw trip records."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .features import haversine_km


def load_raw(path: str | Path, nrows: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(path, nrows=nrows)
    df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"], utc=True, format="mixed")
    return df


def _in_bounds(lon: pd.Series, lat: pd.Series) -> pd.Series:
    return lon.between(*C.LON_BOUNDS) & lat.between(*C.LAT_BOUNDS)


def repair_coordinates(df: pd.DataFrame) -> pd.DataFrame:
    """Swap lat/lon when they were entered the wrong way round, then null what is still invalid.

    The raw data has rows where longitude holds ~40.7 and latitude holds ~-73.9. Those are
    recoverable. Anything else outside the NYC box (e.g. 0, 0) becomes NaN so the model's
    imputer handles it instead of the row producing a 10,000 km "trip".
    """
    df = df.copy()
    for end in ("pickup", "dropoff"):
        lon, lat = f"{end}_longitude", f"{end}_latitude"
        swapped = _in_bounds(df[lat], df[lon]) & ~_in_bounds(df[lon], df[lat])
        df.loc[swapped, [lon, lat]] = df.loc[swapped, [lat, lon]].to_numpy(copy=True)
        invalid = ~_in_bounds(df[lon], df[lat])
        df.loc[invalid, [lon, lat]] = np.nan
    return df


@dataclass
class CleaningReport:
    steps: list[tuple[str, int]] = field(default_factory=list)

    def log(self, step: str, df: pd.DataFrame) -> None:
        self.steps.append((step, len(df)))

    def to_frame(self) -> pd.DataFrame:
        out = pd.DataFrame(self.steps, columns=["step", "rows_left"])
        out["removed"] = (-out["rows_left"].diff()).fillna(0).astype(int)
        return out


def clean_train(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Drop rows that cannot be a real metered trip. Training data only."""
    report = CleaningReport()
    report.log("raw", df)

    df = df.dropna(subset=[C.TARGET, *C.COORD_COLS])
    report.log("drop missing", df)

    df = df[df[C.TARGET].between(C.MIN_FARE, C.MAX_FARE)]
    report.log(f"fare in [{C.MIN_FARE}, {C.MAX_FARE}]", df)

    df = repair_coordinates(df).dropna(subset=C.COORD_COLS)
    report.log("coordinates inside NYC box (after swap repair)", df)

    df = df[df["passenger_count"].between(*C.PASSENGER_RANGE)]
    report.log(f"passengers in {C.PASSENGER_RANGE}", df)

    dist = haversine_km(
        df["pickup_latitude"], df["pickup_longitude"], df["dropoff_latitude"], df["dropoff_longitude"]
    )
    df = df[dist >= C.MIN_TRIP_KM]
    report.log(f"trip >= {C.MIN_TRIP_KM} km", df)

    return df.reset_index(drop=True), report


def prepare_inference(df: pd.DataFrame) -> pd.DataFrame:
    """Never drop rows at inference time: every test key needs a prediction."""
    df = repair_coordinates(df)
    df["passenger_count"] = df["passenger_count"].clip(*C.PASSENGER_RANGE)
    return df
