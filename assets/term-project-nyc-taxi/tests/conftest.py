import numpy as np
import pandas as pd
import pytest


def make_trips(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """Synthetic but plausible Manhattan trips whose fare is linear in distance."""
    rng = np.random.default_rng(seed)
    plat = rng.uniform(40.70, 40.80, n)
    plon = rng.uniform(-74.02, -73.93, n)
    dlat = plat + rng.normal(0, 0.02, n)
    dlon = plon + rng.normal(0, 0.02, n)
    km = np.hypot((dlat - plat) * 111, (dlon - plon) * 84)
    return pd.DataFrame({
        "key": [f"k{i}" for i in range(n)],
        "fare_amount": 2.5 + 2.0 * km + rng.normal(0, 0.5, n).clip(-1, 1),
        "pickup_datetime": pd.date_range("2011-01-01", periods=n, freq="7h", tz="UTC"),
        "pickup_longitude": plon,
        "pickup_latitude": plat,
        "dropoff_longitude": dlon,
        "dropoff_latitude": dlat,
        "passenger_count": rng.integers(1, 7, n),
    })


@pytest.fixture
def trips() -> pd.DataFrame:
    return make_trips()
