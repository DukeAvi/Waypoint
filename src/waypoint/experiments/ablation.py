"""Feature ablation with grouped CV.

Drop-one-group and drop-one-feature runs of a fixed LightGBM configuration on
the five trip-grouped folds of the 80 training trips. A group or feature
earns its place if removing it lowers CV Top-1 by at least ``MIN_TOP1_PP``
percentage points or raises CV log loss by at least ``MIN_LOGLOSS_REL``.
"""

from __future__ import annotations

import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from waypoint.config import Config
from waypoint.dataset import load_split
from waypoint.features import ALL_FEATURES, FEATURE_GROUPS
from waypoint.models import get_spec
from waypoint.runlog import run_stage
from waypoint.training import cross_validate, load_or_make_folds

log = logging.getLogger(__name__)

PARAMS = {
    "n_estimators": 200,
    "learning_rate": 0.1,
    "num_leaves": 63,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
}
MIN_TOP1_PP = 0.10
MIN_LOGLOSS_REL = 0.01


def run(cfg: Config) -> None:
    out = cfg.results_dir / "ablation"
    out.mkdir(parents=True, exist_ok=True)
    with run_stage("ablation", cfg, params=PARAMS) as rec:
        data = load_split(cfg, "train")
        folds = load_or_make_folds(cfg.results_dir / "folds.json", data.groups, cfg.cv.n_splits)
        spec = get_spec("lightgbm")
        seed = cfg.cv.seeds[0]

        variants: list[tuple[str, str, list[str]]] = [("baseline", "all", ALL_FEATURES)]
        for g, feats in FEATURE_GROUPS.items():
            variants.append(("drop_group", g, [f for f in ALL_FEATURES if f not in feats]))
        for f in ALL_FEATURES:
            variants.append(("drop_feature", f, [x for x in ALL_FEATURES if x != f]))

        rows = []
        for kind, name, feats in variants:
            res = cross_validate(spec, PARAMS, data, feats, folds, seed)
            for fm in res.fold_metrics:
                rows.append({"kind": kind, "removed": name, **fm})
            log.info(
                "ablation %s %s: top1 %.4f ll %.4f",
                kind,
                name,
                res.mean("top1"),
                res.mean("log_loss"),
            )
        folds_df = pd.DataFrame(rows)
        folds_df.to_csv(out / "ablation_folds.csv", index=False)

        base = folds_df[folds_df["kind"] == "baseline"].set_index("fold")
        summary = []
        for (kind, name), g in folds_df.groupby(["kind", "removed"], sort=False):
            g = g.set_index("fold")
            d_top1 = (g["top1"] - base["top1"]) * 100
            d_ll = (g["log_loss"] - base["log_loss"]) / base["log_loss"]
            summary.append(
                {
                    "kind": kind,
                    "removed": name,
                    "cv_top1": g["top1"].mean(),
                    "cv_macro_f1": g["macro_f1"].mean(),
                    "cv_log_loss": g["log_loss"].mean(),
                    "delta_top1_pp": d_top1.mean(),
                    "delta_top1_pp_se": d_top1.std(ddof=1) / np.sqrt(len(d_top1)),
                    "delta_log_loss_rel": d_ll.mean(),
                    "earns_place": bool(
                        -d_top1.mean() >= MIN_TOP1_PP or d_ll.mean() >= MIN_LOGLOSS_REL
                    ),
                }
            )
        summary_df = pd.DataFrame(summary)
        summary_df.to_csv(out / "ablation_summary.csv", index=False)

        groups_df = summary_df[summary_df["kind"] == "drop_group"]
        kept_groups = groups_df.loc[groups_df["earns_place"], "removed"].tolist()
        feats_df = summary_df[summary_df["kind"] == "drop_feature"]
        weak = feats_df.loc[~feats_df["earns_place"], "removed"].tolist()
        decision = {
            "rule": f"keep if removal lowers CV top-1 by >= {MIN_TOP1_PP} pp or raises CV log loss by >= {MIN_LOGLOSS_REL:.0%}",
            "groups_that_earn_place": kept_groups,
            "groups_that_do_not": [g for g in FEATURE_GROUPS if g not in kept_groups],
            "features_without_individual_effect": weak,
        }
        (out / "ablation_decision.json").write_text(json.dumps(decision, indent=2), "utf-8")
        rec.extra["decision"] = decision
        _plot(summary_df, out)


def _plot(df: pd.DataFrame, out) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), gridspec_kw={"width_ratios": [1, 2]})
    for ax, kind, title in (
        (axes[0], "drop_group", "Drop one feature group"),
        (axes[1], "drop_feature", "Drop one feature"),
    ):
        g = df[df["kind"] == kind].sort_values("delta_top1_pp")
        colors = ["#ea580c" if e else "#9ca3af" for e in g["earns_place"]]
        ax.barh(g["removed"], g["delta_top1_pp"], xerr=g["delta_top1_pp_se"], color=colors)
        ax.axvline(0, color="black", lw=0.8)
        ax.axvline(-MIN_TOP1_PP, color="#dc2626", ls=":", lw=1)
        ax.set(
            title=title, xlabel="change in CV Top-1 vs all features (pp, mean ± s.e. over 5 folds)"
        )
    fig.suptitle("Feature ablation, LightGBM, 5 trip-grouped folds (orange = earns its place)")
    fig.tight_layout()
    fig.savefig(out / "ablation.png", dpi=150)
    plt.close(fig)
