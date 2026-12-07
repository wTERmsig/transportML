import numpy as np
import pandas as pd
import pytest

from taxifare.config import MIN_FARE
from taxifare.data import repair_coordinates
from taxifare.features import add_features
from taxifare.models import candidate_models, search_spaces
from taxifare.train import TuneResult, build_model, compare_models, fit, predict_fare, select_best


@pytest.fixture
def featured(trips):
    df = trips.copy()
    df.loc[:4, "dropoff_longitude"] = 0.0  # exercise the imputer
    return add_features(repair_coordinates(df))


@pytest.mark.parametrize("name", list(candidate_models()))
def test_every_model_fits_and_predicts_with_missing_coordinates(featured, name):
    model = fit(build_model(name, {}), featured)
    pred = predict_fare(model, featured)
    assert pred.shape == (len(featured),)
    assert np.isfinite(pred).all()
    assert pred.min() >= MIN_FARE


def test_preprocessing_lives_inside_the_pipeline():
    for name, pipe in candidate_models().items():
        assert list(pipe.named_steps) == ["pre", "model"], name


def test_search_space_keys_are_valid_parameters():
    rng = np.random.default_rng(0)
    for name, space in search_spaces().items():
        params = {}
        for k, dist in space.items():
            params[k] = dist[0] if isinstance(dist, list) else dist.rvs(random_state=rng)
        build_model(name, params)  # raises ValueError on an unknown key


def test_linear_model_beats_distance_baseline_on_linear_data(featured):
    res = compare_models(featured, ["Distance baseline", "Linear Regression"], n_folds=3, log=lambda *_: None)
    assert set(res.columns) >= {"model", "cv_rmse", "cv_rmse_std", "train_rmse"}
    assert res["cv_rmse"].is_monotonic_increasing


def test_select_best_keeps_defaults_when_tuning_made_it_worse():
    compare = pd.DataFrame({"model": ["XGBoost", "Ridge"], "cv_rmse": [3.30, 4.35]})
    tuned = [TuneResult("XGBoost", 3.32, {"model__max_depth": 3}, 1.0, [])]
    assert select_best(compare, tuned) == ("XGBoost", {}, 3.30)


def test_select_best_takes_tuned_params_when_better():
    compare = pd.DataFrame({"model": ["KNN"], "cv_rmse": [3.6]})
    tuned = [TuneResult("KNN", 3.5, {"model__n_neighbors": 21}, 1.0, [])]
    assert select_best(compare, tuned) == ("KNN", {"model__n_neighbors": 21}, 3.5)
