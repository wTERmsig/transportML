import numpy as np
import pandas as pd
import pytest

from taxifare import config as C
from taxifare.features import ALL_FEATURES, add_features, bearing_deg, haversine_km


def test_one_degree_of_latitude_is_about_111_km():
    assert haversine_km(40.0, -74.0, 41.0, -74.0) == pytest.approx(111.195, abs=0.01)


def test_distance_is_symmetric_and_zero_for_same_point():
    a = haversine_km(40.75, -73.98, 40.64, -73.78)
    b = haversine_km(40.64, -73.78, 40.75, -73.98)
    assert a == pytest.approx(b)
    assert haversine_km(40.75, -73.98, 40.75, -73.98) == 0


def test_distance_propagates_nan():
    assert np.isnan(haversine_km(np.nan, -73.9, 40.7, -73.9))


@pytest.mark.parametrize("dlat, dlon, expected", [(0.1, 0, 0), (0, 0.1, 90), (-0.1, 0, 180), (0, -0.1, 270)])
def test_bearing_compass_points(dlat, dlon, expected):
    assert bearing_deg(40.7, -73.9, 40.7 + dlat, -73.9 + dlon) == pytest.approx(expected, abs=0.1)


def _one_trip(ts_utc: str, plat=40.75, plon=-73.98, dlat=40.76, dlon=-73.97) -> pd.DataFrame:
    return pd.DataFrame({
        "pickup_datetime": [pd.Timestamp(ts_utc, tz="UTC")],
        "pickup_latitude": [plat], "pickup_longitude": [plon],
        "dropoff_latitude": [dlat], "dropoff_longitude": [dlon],
        "passenger_count": [1],
    })


def test_time_features_use_new_york_local_time():
    # 12:00 UTC in July is 08:00 EDT: morning rush, not lunchtime.
    row = add_features(_one_trip("2012-07-02 12:00")).iloc[0]
    assert row["hour"] == 8
    assert row["is_rush_hour"] == 1
    assert row["is_night"] == 0


@pytest.mark.parametrize("ts_utc, local, night", [
    ("2013-01-08 01:30", "20:30 EST", 1),
    ("2013-01-08 10:30", "05:30 EST", 1),
    ("2013-01-08 11:30", "06:30 EST", 0),
    ("2013-01-08 00:30", "19:30 EST", 0),
])
def test_night_surcharge_window_is_8pm_to_6am_local(ts_utc, local, night):
    assert add_features(_one_trip(ts_utc)).iloc[0]["is_night"] == night, local


def test_fare_change_flag():
    before = add_features(_one_trip("2012-09-01 15:00")).iloc[0]
    after = add_features(_one_trip("2012-09-10 15:00")).iloc[0]
    assert (before["after_fare_change"], after["after_fare_change"]) == (0, 1)


def test_airport_flag_set_when_either_end_is_near_jfk():
    jlat, jlon = C.AIRPORTS["jfk"]
    row = add_features(_one_trip("2014-03-03 15:00", dlat=jlat + 0.005, dlon=jlon)).iloc[0]
    assert row["is_jfk"] == 1
    assert row["is_lga"] == 0


def test_all_model_features_are_created(trips):
    out = add_features(trips)
    assert set(ALL_FEATURES) <= set(out.columns)
    assert len(out) == len(trips)
