"""Model comparison.

For every model family: 5-fold trip-grouped CV on the 80 training trips
(three seeds for stochastic models), refit on all training trips, score the
10 student-test trips with trip-bootstrap confidence intervals. Results are
written per model as they finish, so an interrupted run resumes.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve

from waypoint.config import Config
from waypoint.context import TripContext
from waypoint.dataset import SplitData, load_split
from waypoint.features import features_for_groups
from waypoint.inference import classifier_argmax
from waypoint.metrics import (
    bootstrap_ci,
    continuity,
    paired_bootstrap_diff,
    per_trip_stats,
    pooled,
)
from waypoint.models import get_spec
from waypoint.runlog import run_stage
from waypoint.training import cross_validate, fit, load_or_make_folds, predict

log = logging.getLogger(__name__)

BALANCED: dict[str, dict[str, Any]] = {
    "logistic": {"class_weight": "balanced"},
    "decision_tree": {"class_weight": "balanced"},
    "random_forest": {"class_weight": "balanced"},
    "extra_trees": {"class_weight": "balanced"},
    "hist_gb": {"class_weight": "balanced"},
    "lightgbm": {"class_weight": "balanced"},
    "xgboost": {"scale_pos_weight": None},  # set from the training class ratio
    "catboost": {"auto_class_weights": "Balanced"},
}

TOP1_TOLERANCE_PP = 0.25


def _continuity_for(
    pred: np.ndarray, test: SplitData, contexts: dict[str, TripContext], cfg: Config
) -> pd.DataFrame:
    rows = []
    for trip_id, ctx in contexts.items():
        mask = test.table["trip_id"].to_numpy() == trip_id
        tab = test.table.loc[mask]
        arcs = classifier_argmax(tab, pred[mask], ctx.trip.n_obs)
        c, pairs = continuity(
            arcs,
            ctx.t,
            ctx.network,
            ctx.paths,
            cfg.continuity.max_speed_mps,
            cfg.continuity.slack_m,
        )
        rows.append({"trip_id": trip_id, "continuity": c, "pairs": pairs})
    return pd.DataFrame(rows)


def evaluate_model(
    name: str,
    cfg: Config,
    train: SplitData,
    test: SplitData,
    folds: list[list[str]],
    features: list[str],
    contexts: dict[str, TripContext],
    probe_trips: list[str],
    params: dict[str, Any] | None = None,
    seeds: list[int] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    spec = get_spec(name)
    params = {**spec.defaults, **(params or {})}
    if seeds is None:
        seeds = cfg.cv.seeds if spec.stochastic else cfg.cv.seeds[:1]
    max_rows = cfg.comparison.knn_max_train_rows if name == "knn" else None

    cv_folds, test_stats, fit_s, infer_s, test_probs, seed_rows = [], [], [], [], [], []
    history = None
    probe_mask = np.isin(train.table["trip_id"].to_numpy(), probe_trips)
    probe_stats = []
    for i, seed in enumerate(seeds):
        cv = cross_validate(
            spec, params, train, features, folds, seed, max_rows, record_history=(i == 0)
        )
        if i == 0:
            history = cv.history
        cv_folds.append(pd.DataFrame(cv.fold_metrics).assign(seed=seed))
        est, secs = fit(spec, params, train.table, features, seed, max_rows)
        fit_s.append(secs)
        p, pred_secs = predict(est, test.table, features)
        infer_s.append(pred_secs)
        test_probs.append(p)
        st = per_trip_stats(test.table, p)
        test_stats.append(st)
        probe_p, _ = predict(est, train.table.loc[probe_mask], features)
        probe_stats.append(per_trip_stats(train.table.loc[probe_mask], probe_p))
        seed_rows.append(
            {
                "seed": seed,
                "cv_top1": cv.mean("top1"),
                "cv_macro_f1": cv.mean("macro_f1"),
                "test_top1": pooled(st)["top1"],
                "test_macro_f1": pooled(st)["macro_f1"],
            }
        )
        log.info(
            "%s seed %d: cv top1 %.4f test top1 %.4f fit %.1fs",
            name,
            seed,
            cv.mean("top1"),
            pooled(st)["top1"],
            secs,
        )

    folds_df = pd.concat(cv_folds, ignore_index=True)
    by_fold = folds_df.groupby("fold")[
        ["top1", "macro_f1", "log_loss", "precision", "recall"]
    ].mean()
    avg_stats = pd.concat(test_stats).groupby("trip_id", as_index=False).mean(numeric_only=True)
    test_metrics = pooled(avg_stats)
    ci = bootstrap_ci(avg_stats, cfg.cv.bootstrap_resamples, cfg.seed)
    probe = pooled(
        pd.concat(probe_stats).groupby("trip_id", as_index=False).mean(numeric_only=True)
    )
    p_mean = np.mean(test_probs, axis=0)
    cont = _continuity_for(test_probs[0], test, contexts, cfg)
    usable = test.fixes[test.fixes["trip_usable"]]
    seeds_df = pd.DataFrame(seed_rows)

    row: dict[str, Any] = {
        "model": name,
        "family": spec.family,
        "config": json.dumps(
            {k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()}
        ),
        "seeds": "|".join(str(s) for s in seeds),
        "n_features": len(features),
        "cv_macro_f1": by_fold["macro_f1"].mean(),
        "cv_macro_f1_std": by_fold["macro_f1"].std(ddof=1),
        "cv_top1": by_fold["top1"].mean(),
        "cv_top1_std": by_fold["top1"].std(ddof=1),
        "cv_log_loss": by_fold["log_loss"].mean(),
        "cv_top1_seed_std": seeds_df["cv_top1"].std(ddof=1) if len(seeds) > 1 else np.nan,
        "train_probe_top1": probe["top1"],
        "train_probe_log_loss": probe["log_loss"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_precision": test_metrics["precision"],
        "test_recall": test_metrics["recall"],
        "test_accuracy": test_metrics["accuracy"],
        "test_top1": test_metrics["top1"],
        "test_log_loss": test_metrics["log_loss"],
        "test_top1_seed_std": seeds_df["test_top1"].std(ddof=1) if len(seeds) > 1 else np.nan,
        "test_continuity": float(np.average(cont["continuity"], weights=cont["pairs"])),
        "test_candidate_miss_rate": float(1 - usable["ref_in_candidates"].mean()),
        "train_time_s": float(np.mean(fit_s)),
        "inference_ms_per_1k_rows": float(np.mean(infer_s) / len(test.table) * 1e6),
        "test_inference_s": float(np.mean(infer_s)),
        "train_rows": int(min(max_rows or 10**12, int(train.table["reliable"].sum()))),
    }
    for k, (lo, hi) in ci.items():
        row[f"test_{k}_lo"], row[f"test_{k}_hi"] = lo, hi

    extras = {
        "folds": folds_df.assign(model=name),
        "test_trip_stats": avg_stats.assign(model=name),
        "test_prob": p_mean,
        "test_prob_seed0": test_probs[0],
        "history": history,
        "continuity": cont.assign(model=name),
        "seeds": seeds_df.assign(model=name),
    }
    return row, extras


def run(cfg: Config) -> None:
    out = cfg.results_dir / "comparison"
    per_model = out / "models"
    per_model.mkdir(parents=True, exist_ok=True)
    with run_stage("compare", cfg) as rec:
        train, test = load_split(cfg, "train"), load_split(cfg, "student_test")
        folds = load_or_make_folds(cfg.results_dir / "folds.json", train.groups, cfg.cv.n_splits)
        features = features_for_groups(cfg.features.groups)
        contexts = {
            t: TripContext.load(cfg.dev_dir, t, cfg) for t in test.fixes["trip_id"].unique()
        }
        rng = np.random.default_rng(cfg.seed)
        probe_trips = sorted(
            rng.choice(sorted(train.fixes["trip_id"].unique()), 16, replace=False).tolist()
        )
        rec.extra.update(features=features, probe_trips=probe_trips)
        (out / "probe_trips.json").write_text(json.dumps(probe_trips), "utf-8")

        for name in cfg.comparison.models:
            target = per_model / f"{name}.json"
            if target.is_file():
                log.info("skipping %s (already in %s)", name, target)
                continue
            t0 = time.time()
            row, extras = evaluate_model(
                name, cfg, train, test, folds, features, contexts, probe_trips
            )
            row["wall_clock_s"] = time.time() - t0
            _save_model_outputs(per_model, name, row, extras)

        table = collect(out)
        selection = select(table)
        (out / "selection.json").write_text(json.dumps(selection, indent=2), "utf-8")
        rec.extra["selection"] = selection
        imbalance_study(
            cfg, train, test, folds, features, contexts, probe_trips, selection["model"], out
        )
        significance(cfg, out, selection["model"])
        make_plots(cfg, out, test)


def _save_model_outputs(
    per_model: Path, name: str, row: dict[str, Any], extras: dict[str, Any]
) -> None:
    extras["folds"].to_csv(per_model / f"{name}_folds.csv", index=False)
    extras["test_trip_stats"].to_csv(per_model / f"{name}_test_trips.csv", index=False)
    extras["continuity"].to_csv(per_model / f"{name}_continuity.csv", index=False)
    extras["seeds"].to_csv(per_model / f"{name}_seeds.csv", index=False)
    np.save(per_model / f"{name}_test_prob.npy", extras["test_prob"].astype(np.float32))
    np.save(per_model / f"{name}_test_prob_seed0.npy", extras["test_prob_seed0"].astype(np.float32))
    if extras["history"]:
        pd.DataFrame(extras["history"]).to_csv(per_model / f"{name}_history.csv", index=False)
    (per_model / f"{name}.json").write_text(json.dumps(row, indent=2, default=float), "utf-8")


def collect(out: Path) -> pd.DataFrame:
    rows = [json.loads(p.read_text("utf-8")) for p in sorted((out / "models").glob("*.json"))]
    table = pd.DataFrame(rows).sort_values("cv_top1", ascending=False)
    table.to_csv(out / "model_comparison.csv", index=False)
    return table


def select(table: pd.DataFrame) -> dict[str, Any]:
    """Primary metric: CV Top-1. Among models within TOP1_TOLERANCE_PP of the
    best, prefer lower CV log loss (better emissions for the HMM), then faster
    inference."""
    best = table["cv_top1"].max()
    near = table[table["cv_top1"] >= best - TOP1_TOLERANCE_PP / 100].sort_values(
        ["cv_log_loss", "inference_ms_per_1k_rows"]
    )
    pick = near.iloc[0]
    return {
        "model": pick["model"],
        "primary_metric": "cv_top1",
        "rule": (
            f"highest CV Top-1; among models within {TOP1_TOLERANCE_PP} pp of the best, "
            "lowest CV log loss, then fastest inference"
        ),
        "best_cv_top1": float(best),
        "shortlist": near[
            ["model", "cv_top1", "cv_top1_std", "cv_log_loss", "inference_ms_per_1k_rows"]
        ].to_dict("records"),
    }


def imbalance_study(
    cfg, train, test, folds, features, contexts, probe_trips, name: str, out: Path
) -> None:
    """Same model with and without class re-weighting (one seed)."""
    target = out / "imbalance.csv"
    if target.is_file() or name not in BALANCED:
        return
    seed = cfg.cv.seeds[:1]
    balanced = dict(BALANCED[name])
    if "scale_pos_weight" in balanced:
        y = train.table.loc[train.table["reliable"], "label"]
        balanced["scale_pos_weight"] = float((y == 0).sum() / (y == 1).sum())
    rows = []
    for label, extra in (("unweighted", {}), ("balanced", balanced)):
        row, _ = evaluate_model(
            name, cfg, train, test, folds, features, contexts, probe_trips, extra, seed
        )
        rows.append({"weighting": label, **row})
    pd.DataFrame(rows).to_csv(target, index=False)


def significance(cfg: Config, out: Path, chosen: str) -> None:
    """Paired trip-bootstrap differences in student-test Top-1 vs the chosen model."""
    base = pd.read_csv(out / "models" / f"{chosen}_test_trips.csv")
    rows = []
    for path in sorted((out / "models").glob("*_test_trips.csv")):
        other = pd.read_csv(path)
        name = other["model"].iloc[0]
        m = base.merge(other, on="trip_id", suffixes=("_a", "_b"))
        a = m["top1_correct_a"] / m["fixes_a"]
        b = m["top1_correct_b"] / m["fixes_b"]
        d, lo, hi = paired_bootstrap_diff(a, b, m["fixes_a"], cfg.cv.bootstrap_resamples, cfg.seed)
        rows.append(
            {
                "model": name,
                "chosen": chosen,
                "delta_top1_chosen_minus_model": d,
                "ci_lo": lo,
                "ci_hi": hi,
                "inside_noise": bool(lo <= 0 <= hi),
            }
        )
    pd.DataFrame(rows).to_csv(out / "significance_vs_chosen.csv", index=False)


# figures

ACCENT = "#ea580c"
GREY = "#9ca3af"


def _bar(ax, names, values, err=None, lo=None, hi=None, highlight=None, title="", xlabel=""):
    colors = [ACCENT if n == highlight else GREY for n in names]
    if lo is not None:
        err = np.vstack([np.asarray(values) - np.asarray(lo), np.asarray(hi) - np.asarray(values)])
    ax.barh(names, values, xerr=err, color=colors, capsize=3)
    ax.invert_yaxis()
    ax.set(title=title, xlabel=xlabel)


def make_plots(cfg: Config, out: Path, test: SplitData) -> None:
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    table = pd.read_csv(out / "model_comparison.csv")
    chosen = json.loads((out / "selection.json").read_text("utf-8"))["model"]
    t = table.sort_values("cv_macro_f1", ascending=False)

    fig, ax = plt.subplots(figsize=(8, 6))
    _bar(
        ax,
        t["model"],
        t["cv_macro_f1"],
        err=t["cv_macro_f1_std"],
        highlight=chosen,
        title="CV macro F1 (5 trip-grouped folds, mean ± fold s.d.)",
        xlabel="macro F1",
    )
    ax.set_xlim(max(0, t["cv_macro_f1"].min() - 0.1), 1)
    fig.tight_layout()
    fig.savefig(fig_dir / "cv_macro_f1.png", dpi=150)
    plt.close(fig)

    t = table.sort_values("test_top1", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    _bar(
        axes[0],
        t["model"],
        t["test_top1"],
        lo=t["test_top1_lo"],
        hi=t["test_top1_hi"],
        highlight=chosen,
        title="Student-test Top-1 accuracy (95% trip-bootstrap CI)",
        xlabel="Top-1",
    )
    _bar(
        axes[1],
        t["model"],
        t["test_macro_f1"],
        lo=t["test_macro_f1_lo"],
        hi=t["test_macro_f1_hi"],
        highlight=chosen,
        title="Student-test macro F1 (95% trip-bootstrap CI)",
        xlabel="macro F1",
    )
    axes[0].set_xlim(max(0, t["test_top1"].min() - 0.1), 1)
    axes[1].set_xlim(max(0, t["test_macro_f1"].min() - 0.1), 1)
    fig.tight_layout()
    fig.savefig(fig_dir / "student_test_top1_macro_f1.png", dpi=150)
    plt.close(fig)

    t = table.sort_values("test_log_loss")
    fig, ax = plt.subplots(figsize=(8, 6))
    _bar(
        ax,
        t["model"],
        t["test_log_loss"],
        lo=t["test_log_loss_lo"],
        hi=t["test_log_loss_hi"],
        highlight=chosen,
        title="Student-test log loss (lower is better, 95% CI)",
        xlabel="log loss (log scale)",
    )
    ax.set_xscale("log")
    fig.tight_layout()
    fig.savefig(fig_dir / "log_loss.png", dpi=150)
    plt.close(fig)

    # Confusion matrices (seed-0 model, threshold 0.5, reliable rows)
    names = table["model"].tolist()
    cols = 4
    rows_n = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(cols * 3.4, rows_n * 3.2))
    mask = test.table["reliable"].to_numpy()
    y = test.table["label"].to_numpy()[mask]
    cm_rows = []
    for ax, name in zip(axes.ravel(), names, strict=False):
        p = np.load(out / "models" / f"{name}_test_prob_seed0.npy")[mask]
        pred = p >= 0.5
        cm = np.array(
            [
                [np.sum(~pred & (y == 0)), np.sum(pred & (y == 0))],
                [np.sum(~pred & (y == 1)), np.sum(pred & (y == 1))],
            ]
        )
        cm_rows.append(
            {"model": name, "tn": cm[0, 0], "fp": cm[0, 1], "fn": cm[1, 0], "tp": cm[1, 1]}
        )
        norm = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(norm, cmap="Oranges", vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(
                j,
                i,
                f"{v}\n{norm[i, j]:.1%}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if norm[i, j] > 0.6 else "black",
            )
        ax.set_xticks([0, 1], ["pred 0", "pred 1"])
        ax.set_yticks([0, 1], ["true 0", "true 1"])
        ax.set_title(name, fontsize=10, color=ACCENT if name == chosen else "black")
    for ax in axes.ravel()[len(names) :]:
        ax.axis("off")
    fig.suptitle("Student-test candidate confusion matrices (threshold 0.5, seed-0 model)")
    fig.tight_layout()
    fig.savefig(fig_dir / "confusion_matrices.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(cm_rows).to_csv(out / "confusion_matrices.csv", index=False)

    # Calibration
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot([0, 1], [0, 1], color="black", lw=0.8, ls="--", label="perfect")
    cal_rows = []
    for name in names:
        p = np.load(out / "models" / f"{name}_test_prob_seed0.npy")[mask]
        frac, mean_p = calibration_curve(y, np.clip(p, 0, 1), n_bins=10, strategy="quantile")
        cal_rows += [
            {"model": name, "mean_predicted": a, "fraction_positive": b}
            for a, b in zip(mean_p, frac, strict=True)
        ]
        ax.plot(
            mean_p,
            frac,
            marker="o",
            ms=3,
            lw=2.5 if name == chosen else 1,
            color=ACCENT if name == chosen else None,
            label=name,
        )
    ax.set(
        xlabel="mean predicted probability",
        ylabel="observed positive rate",
        title="Calibration on student-test candidates (10 quantile bins)",
    )
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(fig_dir / "calibration.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(cal_rows).to_csv(out / "calibration.csv", index=False)

    # Loss curves, only for models with real per-iteration histories
    hist_files = sorted((out / "models").glob("*_history.csv"))
    if hist_files:
        fig, axes = plt.subplots(
            1, len(hist_files), figsize=(4.2 * len(hist_files), 3.8), squeeze=False
        )
        for ax, path in zip(axes.ravel(), hist_files, strict=True):
            h = pd.read_csv(path)
            name = path.name.replace("_history.csv", "")
            ax.plot(h["epoch"], h["train_log_loss"], label="train")
            ax.plot(h["epoch"], h["val_log_loss"], label="validation")
            unit = "epoch" if name.startswith("mlp") else "boosting round"
            ax.set(title=name, xlabel=unit, ylabel="log loss")
            ax.legend()
        fig.suptitle(
            "Training vs validation log loss (fold 1, seed 0); only models with real histories"
        )
        fig.tight_layout()
        fig.savefig(fig_dir / "loss_curves.png", dpi=150)
        plt.close(fig)

    # Selection summary
    fig, ax = plt.subplots(figsize=(9, 6))
    sc = ax.scatter(
        table["inference_ms_per_1k_rows"],
        table["cv_top1"],
        c=np.log10(table["cv_log_loss"]),
        cmap="viridis_r",
        s=80,
        edgecolors=[ACCENT if n == chosen else "none" for n in table["model"]],
        linewidths=2,
    )
    ax.errorbar(
        table["inference_ms_per_1k_rows"],
        table["cv_top1"],
        yerr=table["cv_top1_std"],
        fmt="none",
        ecolor="#d1d5db",
        zorder=0,
    )
    for _, r in table.iterrows():
        ax.annotate(
            r["model"],
            (r["inference_ms_per_1k_rows"], r["cv_top1"]),
            fontsize=8,
            xytext=(4, 4),
            textcoords="offset points",
        )
    ax.set_xscale("log")
    ax.set(
        xlabel="inference time (ms per 1,000 candidate rows, log)",
        ylabel="CV Top-1 (± fold s.d.)",
        title="Model selection: accuracy vs speed, colour = log10 CV log loss",
    )
    fig.colorbar(sc, ax=ax, label="log10 CV log loss")
    fig.tight_layout()
    fig.savefig(fig_dir / "selection_summary.png", dpi=150)
    plt.close(fig)
