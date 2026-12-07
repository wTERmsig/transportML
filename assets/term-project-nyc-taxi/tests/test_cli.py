import json

import pandas as pd
import pytest

from taxifare import config as C
from taxifare.cli import main


@pytest.mark.slow
def test_run_end_to_end_on_sample(tmp_path):
    out = tmp_path / "out"
    rc = main([
        "run", "--train", str(C.SAMPLE_TRAIN), "--test", str(C.SAMPLE_TEST), "--out", str(out),
        "--models", "Distance baseline", "Ridge", "Decision Tree",
        "--folds", "3", "--tune-top", "1", "--n-iter", "2",
    ])
    assert rc == 0
    for f in ["cleaning_report.csv", "cv_results.csv", "tuning_results.csv", "metrics.json", "model.joblib",
              "submission.csv", "figures/eda.png", "figures/model_comparison.png", "figures/holdout.png"]:
        assert (out / f).exists(), f

    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["selected_model"] in {"Distance baseline", "Ridge", "Decision Tree"}
    assert metrics["holdout"]["rmse"] > 0

    sub = pd.read_csv(out / "submission.csv")
    test = pd.read_csv(C.SAMPLE_TEST)
    assert list(sub.columns) == [C.ID_COL, C.TARGET]
    assert len(sub) == len(test)  # dirty test rows still get a prediction
    assert sub[C.TARGET].notna().all() and (sub[C.TARGET] >= C.MIN_FARE).all()

    pred_path = tmp_path / "again.csv"
    main(["predict", "--model", str(out / "model.joblib"), "--input", str(C.SAMPLE_TEST), "--output", str(pred_path)])
    pd.testing.assert_frame_equal(pd.read_csv(pred_path), sub)
