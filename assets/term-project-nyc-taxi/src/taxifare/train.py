"""Model comparison, tuning, selection and final fit."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_validate, train_test_split

from .config import MIN_FARE, RANDOM_STATE, TARGET
from .features import ALL_FEATURES
from .models import candidate_models, search_spaces


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def predict_fare(model, X: pd.DataFrame) -> np.ndarray:
    """No metered trip costs less than the flag drop, so floor predictions there."""
    return np.maximum(model.predict(X[ALL_FEATURES]), MIN_FARE)


def split_holdout(df: pd.DataFrame, frac: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    return train_test_split(df, test_size=frac, random_state=RANDOM_STATE)


def subsample(df: pd.DataFrame, n: int | None) -> pd.DataFrame:
    if n is None or len(df) <= n:
        return df
    return df.sample(n=n, random_state=RANDOM_STATE)


def _kfold(n_folds: int) -> KFold:
    return KFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)


def compare_models(df: pd.DataFrame, names: list[str] | None = None, n_folds: int = 5, log=print) -> pd.DataFrame:
    """K-fold CV RMSE for each candidate with its default hyperparameters."""
    models = candidate_models()
    names = names or list(models)
    X, y = df[ALL_FEATURES], df[TARGET].to_numpy()
    rows = []
    for name in names:
        t0 = time.perf_counter()
        cv = cross_validate(
            models[name], X, y, cv=_kfold(n_folds), scoring="neg_root_mean_squared_error",
            return_train_score=True, n_jobs=1,
        )
        test, train = -cv["test_score"], -cv["train_score"]
        rows.append({
            "model": name,
            "cv_rmse": test.mean(),
            "cv_rmse_std": test.std(),
            "train_rmse": train.mean(),
            "seconds": time.perf_counter() - t0,
        })
        log(f"  {name:<20} CV RMSE ${test.mean():.3f} ± {test.std():.3f}   ({rows[-1]['seconds']:.1f}s)")
    return pd.DataFrame(rows).sort_values("cv_rmse").reset_index(drop=True)


@dataclass
class TuneResult:
    model: str
    cv_rmse: float
    params: dict
    seconds: float
    history: list[float]


def tune_models(df: pd.DataFrame, names: list[str], n_iter: int = 10, n_folds: int = 5, log=print) -> list[TuneResult]:
    models, spaces = candidate_models(), search_spaces()
    X, y = df[ALL_FEATURES], df[TARGET].to_numpy()
    results = []
    for name in names:
        if name not in spaces:
            continue
        t0 = time.perf_counter()
        search = RandomizedSearchCV(
            models[name], spaces[name], n_iter=n_iter, cv=_kfold(n_folds),
            scoring="neg_root_mean_squared_error", random_state=RANDOM_STATE, n_jobs=1, refit=False,
        )
        search.fit(X, y)
        res = TuneResult(
            model=name,
            cv_rmse=-search.best_score_,
            params={k: _to_builtin(v) for k, v in search.best_params_.items()},
            seconds=time.perf_counter() - t0,
            history=list(-search.cv_results_["mean_test_score"]),
        )
        results.append(res)
        log(f"  {name:<20} tuned CV RMSE ${res.cv_rmse:.3f}   ({res.seconds:.1f}s)")
    return results


def _to_builtin(v):
    return v.item() if isinstance(v, np.generic) else v


def select_best(compare: pd.DataFrame, tuned: list[TuneResult]) -> tuple[str, dict, float]:
    """Pick the lowest CV RMSE across default AND tuned configs.

    A random search with few iterations can land on something worse than the defaults;
    in that case the defaults win.
    """
    candidates = [(r.model, {}, r.cv_rmse) for r in compare.itertuples()]
    candidates += [(t.model, t.params, t.cv_rmse) for t in tuned]
    return min(candidates, key=lambda c: c[2])


def build_model(name: str, params: dict):
    model = clone(candidate_models()[name])
    return model.set_params(**params) if params else model


def fit(model, df: pd.DataFrame):
    return model.fit(df[ALL_FEATURES], df[TARGET].to_numpy())


def evaluate(model, df: pd.DataFrame) -> dict:
    pred = predict_fare(model, df)
    y = df[TARGET].to_numpy()
    return {"rmse": rmse(y, pred), "mae": float(mean_absolute_error(y, pred)), "n": len(df)}
