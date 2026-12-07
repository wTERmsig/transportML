"""Model zoo and search spaces.

Every model is wrapped in one sklearn Pipeline with its own preprocessing, so scaling and
imputation are fit inside each CV fold. That keeps validation folds unseen, which a scaler
fit once on the whole training set does not.
"""

from __future__ import annotations

import warnings

from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.svm import LinearSVR
from sklearn.tree import DecisionTreeRegressor

from .config import RANDOM_STATE
from .features import BINARY_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES

try:
    from xgboost import XGBRegressor
except Exception as exc:  # noqa: BLE001 - ImportError, or XGBoostError when libomp is missing on macOS
    XGBRegressor = None
    warnings.warn(f"XGBoost unavailable ({type(exc).__name__}); it will be skipped.", stacklevel=1)


def build_preprocessor(numeric: list[str] | None = None, poly_degree: int = 1) -> ColumnTransformer:
    """Impute + scale numeric columns, one-hot hour/day, pass binary flags through.

    Passing `numeric` restricts the model to those columns only (used by the baseline).
    """
    full = numeric is None
    numeric = NUMERIC_FEATURES if full else numeric
    numeric_steps = [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    if poly_degree > 1:
        numeric_steps.append(("poly", PolynomialFeatures(degree=poly_degree, include_bias=False)))
    transformers = [("num", Pipeline(numeric_steps), list(numeric))]
    if full:
        transformers += [
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("bin", "passthrough", BINARY_FEATURES),
        ]
    return ColumnTransformer(transformers, sparse_threshold=0)


def make_pipeline(model, poly_degree: int = 1, numeric: list[str] | None = None) -> Pipeline:
    return Pipeline([("pre", build_preprocessor(numeric, poly_degree)), ("model", model)])


def candidate_models() -> dict[str, Pipeline]:
    """The algorithms required by the course brief, plus a distance-only baseline."""
    models = {
        "Distance baseline": make_pipeline(LinearRegression(), numeric=["distance_km"]),
        "Linear Regression": make_pipeline(LinearRegression()),
        "Polynomial (d=2)": make_pipeline(LinearRegression(), poly_degree=2),
        "Ridge": make_pipeline(Ridge(alpha=1.0)),
        "LASSO": make_pipeline(Lasso(alpha=0.01, max_iter=5000)),
        "KNN": make_pipeline(KNeighborsRegressor(n_neighbors=10, weights="distance", n_jobs=-1)),
        "Linear SVM": make_pipeline(
            LinearSVR(C=1.0, epsilon=0.5, max_iter=5000, dual="auto", random_state=RANDOM_STATE)
        ),
        "Decision Tree": make_pipeline(
            DecisionTreeRegressor(max_depth=10, min_samples_leaf=10, random_state=RANDOM_STATE)
        ),
        "Random Forest": make_pipeline(
            RandomForestRegressor(
                n_estimators=100, max_depth=12, min_samples_leaf=10, n_jobs=-1, random_state=RANDOM_STATE
            )
        ),
    }
    if XGBRegressor is not None:
        models["XGBoost"] = make_pipeline(
            XGBRegressor(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                n_jobs=-1,
                random_state=RANDOM_STATE,
                verbosity=0,
            )
        )
    return models


def search_spaces() -> dict[str, dict]:
    """RandomizedSearchCV distributions, keyed by the names in candidate_models()."""
    spaces = {
        "Ridge": {"model__alpha": loguniform(1e-3, 1e3)},
        "LASSO": {"model__alpha": loguniform(1e-4, 10)},
        "KNN": {
            "model__n_neighbors": randint(3, 40),
            "model__weights": ["uniform", "distance"],
            "model__p": [1, 2],
        },
        "Linear SVM": {"model__C": loguniform(1e-2, 1e2), "model__epsilon": uniform(0.0, 2.0)},
        "Decision Tree": {
            "model__max_depth": randint(4, 25),
            "model__min_samples_leaf": randint(1, 50),
            "model__max_features": [None, "sqrt"],
        },
        "Random Forest": {
            "model__n_estimators": randint(100, 300),
            "model__max_depth": randint(8, 25),
            "model__min_samples_leaf": randint(1, 20),
            "model__max_features": [0.5, 0.8, 1.0],
        },
    }
    if XGBRegressor is not None:
        spaces["XGBoost"] = {
            "model__n_estimators": randint(300, 1200),
            "model__learning_rate": loguniform(0.01, 0.2),
            "model__max_depth": randint(4, 10),
            "model__min_child_weight": randint(1, 20),
            "model__subsample": uniform(0.6, 0.4),
            "model__colsample_bytree": uniform(0.6, 0.4),
            "model__reg_lambda": loguniform(1e-2, 10),
        }
    return spaces
