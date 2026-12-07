"""Command line entry point: `taxifare eda | run | predict`."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import pandas as pd

from . import __version__, plots
from . import config as C
from .data import clean_train, load_raw, prepare_inference
from .features import add_features
from .models import candidate_models, search_spaces
from .train import (
    build_model,
    compare_models,
    evaluate,
    fit,
    predict_fare,
    select_best,
    split_holdout,
    subsample,
    tune_models,
)


def log(msg: str = "") -> None:
    print(msg, flush=True)


def _load_clean(args) -> pd.DataFrame:
    raw = load_raw(args.train, nrows=args.nrows)
    clean, report = clean_train(raw)
    rep = report.to_frame()
    rep.to_csv(args.out / "cleaning_report.csv", index=False)
    log("Cleaning:")
    for r in rep.itertuples():
        log(f"  {r.step:<48} {r.rows_left:>9,} rows  (-{r.removed:,})")
    return add_features(clean)


def cmd_eda(args) -> None:
    df = _load_clean(args)
    log(f"EDA figure -> {plots.plot_eda(df, args.out / 'figures' / 'eda.png')}")
    m = plots.make_map(df, args.out / "taxi_map.html")
    log(f"Map -> {m}" if m else "Map skipped (folium not installed)")


def cmd_run(args) -> None:
    t0 = time.perf_counter()
    df = _load_clean(args)
    train, holdout = split_holdout(df, args.holdout)
    cv_set = subsample(train, args.cv_rows)
    log(f"\nSplit: train {len(train):,} | holdout {len(holdout):,} | CV/tuning sample {len(cv_set):,}")

    names = args.models or list(candidate_models())
    log(f"\n[1/4] {args.folds}-fold CV with default hyperparameters")
    compare = compare_models(cv_set, names, args.folds, log=log)
    compare.to_csv(args.out / "cv_results.csv", index=False, float_format="%.4f")

    tuned = []
    if args.tune_top > 0:
        tunable = search_spaces()
        to_tune = [m for m in compare["model"] if m in tunable][: args.tune_top]
        log(f"\n[2/4] Randomized search ({args.n_iter} draws) on top {len(to_tune)}: {', '.join(to_tune)}")
        tuned = tune_models(cv_set, to_tune, args.n_iter, args.folds, log=log)
    tuned_df = pd.DataFrame([t.__dict__ for t in tuned]).drop(columns="history", errors="ignore")
    if len(tuned_df):
        tuned_df.to_csv(args.out / "tuning_results.csv", index=False, float_format="%.4f")

    name, params, cv_rmse = select_best(compare, tuned)
    log(f"\n[3/4] Selected: {name} {'(tuned)' if params else '(defaults)'}  CV RMSE ${cv_rmse:.3f}")
    model = fit(build_model(name, params), train)
    holdout_metrics = evaluate(model, holdout)
    baseline = fit(build_model("Distance baseline", {}), train)
    baseline_metrics = evaluate(baseline, holdout)
    log(f"  holdout RMSE ${holdout_metrics['rmse']:.3f} | MAE ${holdout_metrics['mae']:.3f} "
        f"(distance-only baseline RMSE ${baseline_metrics['rmse']:.3f})")

    if not args.no_plots:
        fig = args.out / "figures"
        plots.plot_eda(df, fig / "eda.png")
        plots.plot_model_comparison(compare, tuned_df if len(tuned_df) else None, fig / "model_comparison.png")
        plots.plot_holdout(holdout[C.TARGET].to_numpy(), predict_fare(model, holdout), name, fig / "holdout.png")
        plots.plot_feature_importance(model, fig / "feature_importance.png")

    log("\n[4/4] Refit on all cleaned data and predict the test set")
    final = fit(build_model(name, params), df)
    joblib.dump(final, args.out / "model.joblib")
    submission = None
    if args.test and Path(args.test).exists():
        submission = _predict_file(final, Path(args.test), args.out / "submission.csv")

    metrics = {
        "version": __version__,
        "selected_model": name,
        "tuned_params": params,
        "tuned_models": [t.model for t in tuned],
        "cv_rmse": round(cv_rmse, 4),
        "holdout": {k: round(v, 4) if isinstance(v, float) else v for k, v in holdout_metrics.items()},
        "holdout_distance_baseline": {
            k: round(v, 4) if isinstance(v, float) else v for k, v in baseline_metrics.items()
        },
        "rows": {"clean": len(df), "train": len(train), "holdout": len(holdout), "cv_sample": len(cv_set)},
        "settings": {"folds": args.folds, "n_iter": args.n_iter, "tune_top": args.tune_top, "nrows": args.nrows},
        "test_predictions": submission,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log(f"\nDone in {metrics['seconds']}s. Outputs in {args.out}")


def _predict_file(model, src: Path, dst: Path) -> int:
    test = add_features(prepare_inference(load_raw(src)))
    out = pd.DataFrame({C.ID_COL: test[C.ID_COL], C.TARGET: predict_fare(model, test).round(2)})
    out.to_csv(dst, index=False)
    log(f"  {len(out):,} predictions -> {dst}")
    return len(out)


def cmd_predict(args) -> None:
    _predict_file(joblib.load(args.model), Path(args.input), Path(args.output))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="taxifare", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def data_args(sp):
        sp.add_argument("--train", type=Path, default=C.RAW_TRAIN, help="training CSV")
        sp.add_argument("--nrows", type=int, default=None, help="read only the first N rows")
        sp.add_argument("--out", type=Path, default=C.DEFAULT_OUT, help="output directory")

    eda = sub.add_parser("eda", help="clean the data, draw EDA figures and the pickup map")
    data_args(eda)
    eda.set_defaults(func=cmd_eda)

    run = sub.add_parser("run", help="compare, tune, select, evaluate and predict")
    data_args(run)
    run.add_argument("--test", type=Path, default=C.RAW_TEST, help="unlabelled CSV to predict")
    run.add_argument("--models", nargs="+", choices=list(candidate_models()), help="subset of models")
    run.add_argument("--folds", type=int, default=5)
    run.add_argument("--holdout", type=float, default=0.2, help="fraction kept aside for final scoring")
    run.add_argument("--cv-rows", type=int, default=100_000,
                     help="rows sampled for CV and tuning (KNN/SVM/poly are slow on 400k rows)")
    run.add_argument("--tune-top", type=int, default=3, help="tune the N best tunable models from CV (0 = skip)")
    run.add_argument("--n-iter", type=int, default=15, help="random-search draws per tuned model")
    run.add_argument("--no-plots", action="store_true")
    run.set_defaults(func=cmd_run)

    pred = sub.add_parser("predict", help="score a CSV with a saved model")
    pred.add_argument("--model", type=Path, default=C.DEFAULT_OUT / "model.joblib")
    pred.add_argument("--input", type=Path, default=C.RAW_TEST)
    pred.add_argument("--output", type=Path, default=C.DEFAULT_OUT / "submission.csv")
    pred.set_defaults(func=cmd_predict)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if hasattr(args, "out"):
        args.out.mkdir(parents=True, exist_ok=True)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
