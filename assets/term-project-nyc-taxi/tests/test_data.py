import numpy as np
import pandas as pd

from taxifare import config as C
from taxifare.data import clean_train, load_raw, prepare_inference, repair_coordinates


def test_swapped_lat_lon_is_repaired(trips):
    df = trips.head(3).copy()
    orig = df.loc[0, ["pickup_latitude", "pickup_longitude"]].to_numpy(dtype=float, copy=True)
    df.loc[0, ["pickup_latitude", "pickup_longitude"]] = orig[::-1]
    fixed = repair_coordinates(df)
    np.testing.assert_allclose(fixed.loc[0, ["pickup_latitude", "pickup_longitude"]].to_numpy(dtype=float), orig)
    pd.testing.assert_frame_equal(fixed.iloc[1:], df.iloc[1:])


def test_unrecoverable_coordinates_become_nan(trips):
    df = trips.head(2).copy()
    df.loc[0, ["dropoff_latitude", "dropoff_longitude"]] = 0.0
    fixed = repair_coordinates(df)
    assert fixed.loc[0, ["dropoff_latitude", "dropoff_longitude"]].isna().all()
    assert fixed.loc[0, ["pickup_latitude", "pickup_longitude"]].notna().all()


def test_clean_train_drops_each_kind_of_bad_row(trips):
    df = trips.copy()
    df.loc[0, "fare_amount"] = -5           # negative fare
    df.loc[1, "fare_amount"] = 1.0          # below flag drop
    df.loc[2, "pickup_longitude"] = 0.0     # null island
    df.loc[3, "passenger_count"] = 0
    df.loc[4, ["dropoff_latitude", "dropoff_longitude"]] = df.loc[4, ["pickup_latitude", "pickup_longitude"]].to_numpy(dtype=float, copy=True)
    df.loc[5, "dropoff_latitude"] = np.nan

    baseline, _ = clean_train(trips)
    clean, report = clean_train(df)

    assert set(clean["key"]).isdisjoint({f"k{i}" for i in range(6)})
    assert set(baseline["key"]) - set(clean["key"]) == {f"k{i}" for i in range(6)}
    rep = report.to_frame()
    assert rep["rows_left"].is_monotonic_decreasing
    assert rep["removed"].sum() == len(df) - len(clean)


def test_clean_train_keeps_swapped_rows_after_repair(trips):
    df = trips.copy()
    df.loc[0, ["pickup_latitude", "pickup_longitude"]] = df.loc[0, ["pickup_longitude", "pickup_latitude"]].to_numpy(dtype=float, copy=True)
    clean, _ = clean_train(df)
    assert "k0" in set(clean["key"])


def test_prepare_inference_never_drops_rows(trips):
    df = trips.copy()
    df.loc[0, "pickup_longitude"] = 0.0
    df.loc[1, "passenger_count"] = 0
    out = prepare_inference(df)
    assert len(out) == len(df)
    assert out.loc[1, "passenger_count"] == 1


def test_sample_files_load_with_expected_schema():
    tr = load_raw(C.SAMPLE_TRAIN)
    te = load_raw(C.SAMPLE_TEST)
    assert set(C.RAW_COLS) <= set(tr.columns)
    assert set(C.RAW_COLS) <= set(te.columns) and C.TARGET not in te.columns
    assert str(tr["pickup_datetime"].dt.tz) == "UTC"
