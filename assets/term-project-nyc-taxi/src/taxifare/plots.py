"""Figures for the report. Every function writes one PNG (or HTML for the map)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C

BLUE, ORANGE, GREY = "#2E6FB7", "#E8833A", "#9AA5B1"


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_eda(df: pd.DataFrame, path: Path) -> Path:
    """df must already have features (uses local-time hour/day and distance_km)."""
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    fig.suptitle("NYC taxi fares: exploratory analysis (cleaned training data)", fontsize=15, weight="bold")

    ax = axes[0, 0]
    fares = df[C.TARGET].clip(upper=80)
    ax.hist(fares, bins=80, color=BLUE)
    ax.axvline(df[C.TARGET].median(), color=ORANGE, ls="--", label=f"median ${df[C.TARGET].median():.2f}")
    ax.set(title="Fare distribution (clipped at $80)", xlabel="fare ($)", ylabel="trips")
    ax.legend()

    ax = axes[0, 1]
    sub = df[(df["distance_km"] < 40) & (df[C.TARGET] < 120)]
    hb = ax.hexbin(sub["distance_km"], sub[C.TARGET], gridsize=60, bins="log", cmap="Blues")
    fig.colorbar(hb, ax=ax, label="log10(trips)")
    ax.set(title="Fare vs straight-line distance", xlabel="haversine distance (km)", ylabel="fare ($)")

    ax = axes[0, 2]
    pts = df.sample(min(20_000, len(df)), random_state=C.RANDOM_STATE)
    sc = ax.scatter(pts["pickup_longitude"], pts["pickup_latitude"], c=pts[C.TARGET].clip(upper=60),
                    s=1, cmap="YlOrRd", alpha=0.5)
    fig.colorbar(sc, ax=ax, label="fare ($)")
    ax.set(title="Pickups (colour = fare)", xlabel="longitude", ylabel="latitude",
           xlim=(-74.1, -73.7), ylim=(40.6, 40.9))

    ax = axes[1, 0]
    by_hour = df.groupby("hour")[C.TARGET].median()
    ax.bar(by_hour.index, by_hour.values, color=BLUE)
    ax.set(title="Median fare by local hour", xlabel="hour (America/New_York)", ylabel="median fare ($)")

    ax = axes[1, 1]
    by_dow = df.groupby("day_of_week")[C.TARGET].median()
    ax.bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], by_dow.values,
           color=[BLUE] * 5 + [ORANGE] * 2)
    ax.set(title="Median fare by day of week", ylabel="median fare ($)")

    ax = axes[1, 2]
    monthly = df.set_index(df["pickup_datetime"].dt.tz_convert(None))[C.TARGET].resample("QS").median()
    ax.plot(monthly.index, monthly.values, marker="o", color=BLUE)
    ax.axvline(pd.Timestamp(C.FARE_CHANGE_DATE), color=ORANGE, ls="--", label="TLC fare increase")
    ax.set(title="Median fare by quarter", ylabel="median fare ($)")
    ax.legend()

    return _save(fig, path)


def plot_model_comparison(compare: pd.DataFrame, tuned: pd.DataFrame | None, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(compare) + 1.5))
    order = compare.sort_values("cv_rmse", ascending=False)
    y = np.arange(len(order))
    ax.barh(y, order["cv_rmse"], xerr=order["cv_rmse_std"], color=GREY, label="default params", height=0.6)
    if tuned is not None and len(tuned):
        t = order[["model"]].merge(tuned, on="model", how="left")
        mask = t["cv_rmse"].notna()
        ax.scatter(t.loc[mask, "cv_rmse"], y[mask.to_numpy()], color=ORANGE, zorder=3, s=60, label="tuned")
    ax.set_yticks(y, order["model"])
    for yi, v in zip(y, order["cv_rmse"]):
        ax.text(v, yi, f"  ${v:.2f}", va="center", fontsize=9)
    ax.set(xlabel="cross-validated RMSE ($, lower is better)", title="Model comparison")
    ax.legend(loc="lower right")
    return _save(fig, path)


def plot_holdout(y_true: np.ndarray, y_pred: np.ndarray, title: str, path: Path) -> Path:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6))
    lim = float(np.percentile(np.r_[y_true, y_pred], 99.5))
    a1.hexbin(y_true, y_pred, gridsize=70, bins="log", cmap="Blues", extent=(0, lim, 0, lim))
    a1.plot([0, lim], [0, lim], color=ORANGE, ls="--", label="perfect prediction")
    a1.set(title=f"{title}: predicted vs actual (holdout)", xlabel="actual fare ($)", ylabel="predicted fare ($)")
    a1.legend()
    resid = y_pred - y_true
    a2.hist(np.clip(resid, -30, 30), bins=120, color=BLUE)
    a2.axvline(0, color=ORANGE, ls="--")
    a2.set(title="Residuals (predicted - actual, clipped to ±$30)", xlabel="$", ylabel="trips")
    return _save(fig, path)


def plot_feature_importance(model, path: Path, top: int = 20) -> Path | None:
    est = model.named_steps["model"]
    if not hasattr(est, "feature_importances_"):
        return None
    names = model.named_steps["pre"].get_feature_names_out()
    names = [n.split("__", 1)[-1] for n in names]
    imp = pd.Series(est.feature_importances_, index=names).nlargest(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.35 * len(imp) + 1.5))
    ax.barh(imp.index, imp.values, color=BLUE)
    ax.set(title=f"Top {len(imp)} feature importances ({type(est).__name__})", xlabel="importance")
    return _save(fig, path)


def make_map(df: pd.DataFrame, path: Path, n_points: int = 20_000) -> Path | None:
    """Interactive pickup heatmap. Optional: needs `folium` (pip install -e '.[map]')."""
    try:
        import folium
        from folium.plugins import HeatMap
    except ImportError:
        return None
    pts = df.dropna(subset=["pickup_latitude"]).sample(min(n_points, len(df)), random_state=C.RANDOM_STATE)
    m = folium.Map(location=list(C.MIDTOWN), zoom_start=11, tiles="CartoDB positron")
    HeatMap(pts[["pickup_latitude", "pickup_longitude"]].to_numpy().tolist(), radius=8, blur=10,
            name="pickup density").add_to(m)
    for name, (lat, lon) in C.AIRPORTS.items():
        folium.Marker([lat, lon], tooltip=name.upper()).add_to(m)
    folium.LayerControl().add_to(m)
    path.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(path))
    return path
