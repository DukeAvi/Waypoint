"""Build markdown tables and a named-number index from results/.

Writes results/tables/*.md, results/model_comparison.{csv,md} and
results/tables/numbers.json. Nothing here computes a new metric; it only
formats numbers that earlier stages wrote.

Usage: python scripts/make_tables.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from waypoint.config import load_config  # noqa: E402

DISPLAY = {
    "logistic": "Logistic regression",
    "gaussian_nb": "Gaussian naive Bayes",
    "sgd": "SGD (log loss)",
    "knn": "k-nearest neighbours",
    "decision_tree": "Decision tree",
    "random_forest": "Random forest",
    "extra_trees": "Extra trees",
    "hist_gb": "HistGradientBoosting",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "catboost": "CatBoost",
    "mlp_shallow": "MLP, 1 hidden layer",
    "mlp_deep": "MLP, 3 hidden layers",
}


def pct(v: float, nd: int = 1) -> str:
    return f"{100 * v:.{nd}f}%"


def f3(v: float) -> str:
    return f"{v:.3f}"


def key_config(model: str, config: str) -> str:
    cfg = json.loads(config)
    keep = {
        "logistic": ["C"],
        "gaussian_nb": ["var_smoothing"],
        "sgd": ["alpha", "max_iter"],
        "knn": ["n_neighbors", "weights"],
        "decision_tree": ["max_depth", "min_samples_leaf"],
        "random_forest": ["n_estimators", "max_depth", "min_samples_leaf"],
        "extra_trees": ["n_estimators", "max_depth", "min_samples_leaf"],
        "hist_gb": ["max_iter", "learning_rate", "max_leaf_nodes"],
        "lightgbm": ["n_estimators", "learning_rate", "num_leaves"],
        "xgboost": ["n_estimators", "learning_rate", "max_depth"],
        "catboost": ["iterations", "learning_rate", "depth"],
        "mlp_shallow": ["hidden_layer_sizes", "alpha"],
        "mlp_deep": ["hidden_layer_sizes", "alpha"],
    }.get(model, list(cfg)[:3])
    parts = []
    for k in keep:
        v = cfg.get(k)
        if isinstance(v, float):
            v = f"{v:g}"
        if isinstance(v, list):
            v = "x".join(str(x) for x in v)
        parts.append(f"{k}={v}")
    return ", ".join(parts)


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    cfg = load_config()
    res = cfg.results_dir
    out = res / "tables"
    out.mkdir(parents=True, exist_ok=True)
    numbers: dict[str, Any] = {}

    # data
    eda = json.loads((res / "eda" / "summary.json").read_text("utf-8"))
    ds = json.loads((res / "features" / "dataset_summary.json").read_text("utf-8"))
    cand = json.loads((res / "candidates" / "choice.json").read_text("utf-8"))
    trips_df = pd.read_csv(res / "eda" / "trips.csv", dtype={"trip_id": str})
    excluded = trips_df[
        (trips_df["split"] == "train")
        & (trips_df["align_far_frac"] > cfg.reference.max_trip_far_frac)
    ]
    numbers["excluded_trips"] = ", ".join(excluded["trip_id"])
    for _, r in excluded.iterrows():
        numbers[f"route_cover_{r['trip_id']}"] = pct(r["route_covers_fix_frac"], 0)
        numbers[f"far_frac_{r['trip_id']}"] = pct(r["align_far_frac"], 0)
    tr = trips_df[trips_df["split"] == "train"]
    gap_row = tr.loc[tr["dt_max_s"].idxmax()]
    jump_row = tr.loc[tr["jumps_over_70mps"].idxmax()]
    numbers.update(
        {
            "max_gap_trip": gap_row["trip_id"],
            "max_gap_h": f"{gap_row['dt_max_s'] / 3600:.1f}",
            "jump_trip": jump_row["trip_id"],
            "jump_count": int(jump_row["jumps_over_70mps"]),
            "trips_with_jumps": int((tr["jumps_over_70mps"] > 0).sum()),
        }
    )
    for split in ("train", "student_test"):
        e, d = eda[split], ds[split]
        numbers.update(
            {
                f"{split}_trips": e["trips"],
                f"{split}_fixes": f"{e['fixes']:,}",
                f"{split}_epsg_zones": len(e["epsg_codes"]),
                f"{split}_dt_1s": pct(e["dt_exact_1s_frac"]),
                f"{split}_gaps_over_30s": e["gaps_over_30s"],
                f"{split}_trips_gap_over_30s": e["trips_with_gap_over_30s"],
                f"{split}_align_resid_median_m": f"{e['align_resid_median_m']:.1f}",
                f"{split}_align_far": pct(e["align_far_frac"]),
                f"{split}_align_resid_p95_m": f"{e['align_resid_p95_m']:.1f}",
                f"{split}_twin_frac": pct(e["twin_frac_median"], 0),
                f"{split}_nodes_median": f"{e['nodes_median']:,.0f}",
                f"{split}_arcs_median": f"{e['arcs_median']:,.0f}",
                f"{split}_components_median": f"{e['weak_components_median']:.0f}",
                f"{split}_largest_component": pct(e["largest_weak_frac_median"]),
                f"{split}_isolated_nodes": e["isolated_nodes_total"],
                f"{split}_gaps_over_5s": e["gaps_over_5s"],
                f"{split}_fixes_min": e["fixes_per_trip_min"],
                f"{split}_fixes_median": f"{e['fixes_per_trip_median']:,.0f}",
                f"{split}_fixes_max": f"{e['fixes_per_trip_max']:,}",
                f"{split}_trips_far_over_5pct": e["trips_far_frac_over_5pct"],
                f"{split}_nearest_agree": pct(e["align_nearest_agree"]),
                f"{split}_nearest_street_agree": pct(e["align_nearest_street_agree"]),
                f"{split}_route_breaks": e["route_breaks_total"],
                f"{split}_trips_route_breaks": e["trips_with_route_breaks"],
                f"{split}_candidate_rows": f"{d['candidate_rows']:,}",
                f"{split}_reliable_fixes": f"{d['fixes_reliable']:,}",
                f"{split}_reliable_frac": pct(d["fixes_reliable"] / d["fixes"]),
                f"{split}_usable_trips": d["trips_usable"],
                f"{split}_positive_rate": pct(d["positive_rate_reliable"]),
                f"{split}_mean_candidates": f"{d['mean_candidates_per_fix']:.1f}",
                f"{split}_miss_rate": pct(d["miss_rate_usable_trips"], 2),
            }
        )
    numbers.update(
        {
            "cand_radius_m": f"{cand['radius_m']:g}",
            "cand_k": cand["k_nearest"],
            "cand_miss_rate": pct(cand["miss_rate"], 2),
            "cand_mean": f"{cand['mean_candidates']:.1f}",
            "cand_best_miss": pct(cand["best_miss_rate_on_grid"], 2),
            "cand_misses_far_ref": pct(cand["misses_with_far_reference_frac"], 0),
        }
    )
    grid = pd.read_csv(res / "candidates" / "grid.csv")
    g = grid.assign(
        miss=lambda d: (100 * d["miss_rate"]).map(lambda v: f"{v:.2f}%"),
        size=lambda d: d["mean_candidates"].map(lambda v: f"{v:.1f}"),
    )
    piv = g.pivot(index="radius_m", columns="k", values="miss")
    piv.index = [f"R={r:g} m" for r in piv.index]
    piv.columns = [f"K={k}" for k in piv.columns]
    (out / "candidate_grid.md").write_text(md_table(piv.reset_index(names="")), "utf-8")

    # ablation
    ab = pd.read_csv(res / "ablation" / "ablation_summary.csv")
    abg = ab[ab["kind"].isin(["baseline", "drop_group"])].copy()
    abg_md = pd.DataFrame(
        {
            "Removed": abg["removed"].replace({"all": "nothing (all features)"}),
            "CV Top-1": abg["cv_top1"].map(pct),
            "Change (pp)": abg["delta_top1_pp"].map(lambda v: f"{v:+.2f}"),
            "CV log loss": abg["cv_log_loss"].map(lambda v: f"{v:.4f}"),
            "Earns its place": abg["earns_place"].map({True: "yes", False: "no"}),
        }
    )
    abg_md.loc[abg["kind"] == "baseline", ["Change (pp)", "Earns its place"]] = "-"
    (out / "ablation_groups.md").write_text(md_table(abg_md), "utf-8")
    base = ab[ab["kind"] == "baseline"].iloc[0]
    numbers["ablation_base_top1"] = pct(base["cv_top1"])
    for _, r in ab[ab["kind"] == "drop_feature"].iterrows():
        numbers[f"ablation_feat_{r['removed']}_delta"] = f"{r['delta_top1_pp']:+.2f}"
        numbers[f"ablation_feat_{r['removed']}_se"] = f"{r['delta_top1_pp_se']:.2f}"
        numbers[f"ablation_feat_{r['removed']}_ll_rel"] = f"{100 * r['delta_log_loss_rel']:+.1f}%"
    numbers["ablation_no_effect"] = ", ".join(
        ab.loc[(ab["kind"] == "drop_feature") & ~ab["earns_place"].astype(bool), "removed"]
    )
    for _, r in ab[ab["kind"] == "drop_group"].iterrows():
        numbers[f"ablation_drop_{r['removed']}_top1"] = pct(r["cv_top1"])
        numbers[f"ablation_drop_{r['removed']}_delta"] = f"{r['delta_top1_pp']:+.2f}"

    # model comparison
    mc = pd.read_csv(res / "comparison" / "model_comparison.csv")
    sel = json.loads((res / "comparison" / "selection.json").read_text("utf-8"))
    mc.to_csv(res / "model_comparison.csv", index=False)
    brief = pd.DataFrame(
        {
            "Model": mc["model"].map(DISPLAY),
            "Family": mc["family"],
            "Key configuration": [
                key_config(m, c) for m, c in zip(mc["model"], mc["config"], strict=True)
            ],
            "Seeds": mc["seeds"].map(lambda s: len(str(s).split("|"))),
            "CV macro F1": [
                f"{a:.3f} ± {b:.3f}"
                for a, b in zip(mc["cv_macro_f1"], mc["cv_macro_f1_std"], strict=True)
            ],
            "CV Top-1": [
                f"{100 * a:.1f} ± {100 * b:.1f}"
                for a, b in zip(mc["cv_top1"], mc["cv_top1_std"], strict=True)
            ],
            "Test Top-1 [95% CI]": [
                f"{100 * a:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"
                for a, lo, hi in zip(
                    mc["test_top1"], mc["test_top1_lo"], mc["test_top1_hi"], strict=True
                )
            ],
            "Test macro F1": mc["test_macro_f1"].map(f3),
            "Test precision": mc["test_precision"].map(f3),
            "Test recall": mc["test_recall"].map(f3),
            "Test log loss": mc["test_log_loss"].map(lambda v: f"{v:.4f}"),
            "Route continuity": mc["test_continuity"].map(pct),
            "Train s": mc["train_time_s"].map(lambda v: f"{v:.1f}"),
            "Inference ms / 1k rows": mc["inference_ms_per_1k_rows"].map(lambda v: f"{v:.2f}"),
        }
    )
    brief_md = md_table(brief)
    (out / "model_comparison.md").write_text(brief_md, "utf-8")
    (res / "model_comparison.md").write_text(
        "# Model comparison\n\nGenerated by scripts/make_tables.py from results/comparison/. "
        "CV columns: mean ± s.d. over 5 trip-grouped folds of the 80 training trips (seed-averaged). "
        "Test columns: the 10 student_test trips, seed-averaged, with 95% trip-bootstrap intervals. "
        "Top-1 is over fixes with a reliable reference label. Route continuity is for classifier-only "
        "argmax predictions. Candidate miss rate is the same for every model "
        f"({pct(mc['test_candidate_miss_rate'].iloc[0], 2)} on student_test) because all share one candidate set. "
        "Log loss is defined for every model here: all of them output probabilities.\n\n"
        + brief_md,
        "utf-8",
    )
    compact = brief[
        [
            "Model",
            "Family",
            "CV macro F1",
            "CV Top-1",
            "Test Top-1 [95% CI]",
            "Test macro F1",
            "Test log loss",
            "Route continuity",
            "Inference ms / 1k rows",
        ]
    ]
    (out / "model_comparison_compact.md").write_text(md_table(compact), "utf-8")
    chosen = sel["model"]
    numbers["chosen_model"] = DISPLAY[chosen]
    numbers["n_models"] = len(mc)
    numbers["n_families"] = mc["family"].nunique()
    numbers["test_miss_rate"] = pct(mc["test_candidate_miss_rate"].iloc[0], 2)
    for _, r in mc.iterrows():
        m = r["model"]
        numbers.update(
            {
                f"{m}_cv_top1": pct(r["cv_top1"]),
                f"{m}_cv_top1_std": f"{100 * r['cv_top1_std']:.1f}",
                f"{m}_cv_macro_f1": f3(r["cv_macro_f1"]),
                f"{m}_cv_log_loss": f"{r['cv_log_loss']:.4f}",
                f"{m}_test_top1": pct(r["test_top1"]),
                f"{m}_test_macro_f1": f3(r["test_macro_f1"]),
                f"{m}_test_log_loss": f"{r['test_log_loss']:.4f}",
                f"{m}_test_top1_ci": f"{100 * r['test_top1_lo']:.1f} to {100 * r['test_top1_hi']:.1f}%",
                f"{m}_train_probe_top1": pct(r["train_probe_top1"]),
                f"{m}_continuity": pct(r["test_continuity"]),
                f"{m}_infer_ms": f"{r['inference_ms_per_1k_rows']:.2f}",
                f"{m}_train_s": f"{r['train_time_s']:.1f}",
            }
        )
    fit_md = pd.DataFrame(
        {
            "Model": mc["model"].map(DISPLAY),
            "Top-1 on 16 training trips (fit on them)": mc["train_probe_top1"].map(pct),
            "CV Top-1 (held-out trips)": mc["cv_top1"].map(pct),
            "Gap (pp)": ((mc["train_probe_top1"] - mc["cv_top1"]) * 100).map(lambda v: f"{v:+.1f}"),
            "Log loss, training trips": mc["train_probe_log_loss"].map(lambda v: f"{v:.4f}"),
            "CV log loss": mc["cv_log_loss"].map(lambda v: f"{v:.4f}"),
            "Student_test Top-1": mc["test_top1"].map(pct),
        }
    )
    (out / "fit_gap.md").write_text(md_table(fit_md), "utf-8")
    for _, r in mc.iterrows():
        numbers[f"{r['model']}_fit_gap_pp"] = f"{100 * (r['train_probe_top1'] - r['cv_top1']):+.1f}"
        numbers[f"{r['model']}_family"] = r["family"]
        numbers[f"{r['model']}_test_precision"] = f3(r["test_precision"])
        numbers[f"{r['model']}_test_recall"] = f3(r["test_recall"])
        numbers[f"{r['model']}_config"] = key_config(r["model"], r["config"])
    sig = pd.read_csv(res / "comparison" / "significance_vs_chosen.csv")
    numbers["models_inside_noise"] = int(sig.loc[sig["model"] != chosen, "inside_noise"].sum())
    for _, r in sig.iterrows():
        numbers[f"sig_{r['model']}"] = f"{100 * r['delta_top1_chosen_minus_model']:+.2f} pp"
    ch = mc.set_index("model")
    c = ch.loc[chosen]
    for m in mc["model"]:
        numbers[f"{m}_cv_gap_to_chosen_pp"] = f"{100 * (c['cv_top1'] - ch.loc[m, 'cv_top1']):.1f}"
        numbers[f"{m}_speed_vs_chosen"] = (
            f"{c['inference_ms_per_1k_rows'] / ch.loc[m, 'inference_ms_per_1k_rows']:.0f}"
        )
        numbers[f"{m}_slowdown_vs_chosen"] = (
            f"{ch.loc[m, 'inference_ms_per_1k_rows'] / c['inference_ms_per_1k_rows']:.0f}"
        )
    seed_std = mc["cv_top1_seed_std"].dropna() * 100
    numbers["seed_std_min_pp"] = f"{seed_std.min():.2f}"
    numbers["seed_std_max_pp"] = f"{seed_std.max():.2f}"
    numbers["fold_std_min_pp"] = f"{100 * mc['cv_top1_std'].min():.1f}"
    numbers["fold_std_max_pp"] = f"{100 * mc['cv_top1_std'].max():.1f}"
    numbers["chosen_test_ci_width_pp"] = f"{100 * (c['test_top1_hi'] - c['test_top1_lo']):.1f}"
    folds_df = pd.read_csv(res / "comparison" / "models" / f"{chosen}_folds.csv")
    numbers["chosen_fold1_top1"] = pct(folds_df.loc[folds_df["fold"] == 0, "top1"].mean())
    for hist_path in sorted((res / "comparison" / "models").glob("*_history.csv")):
        h = pd.read_csv(hist_path)
        name = hist_path.name.replace("_history.csv", "")
        if "epoch" in h:
            numbers[f"{name}_epochs"] = int(h["epoch"].max())
            numbers[f"{name}_best_epoch"] = int(h.loc[h["val_log_loss"].idxmin(), "epoch"])
    sig_md = pd.DataFrame(
        {
            "Model": sig["model"].map(DISPLAY),
            f"{DISPLAY[chosen]} minus model, test Top-1 (pp)": sig[
                "delta_top1_chosen_minus_model"
            ].map(lambda v: f"{100 * v:+.2f}"),
            "95% CI (pp)": [
                f"[{100 * a:+.2f}, {100 * b:+.2f}]"
                for a, b in zip(sig["ci_lo"], sig["ci_hi"], strict=True)
            ],
            "Inside noise": sig["inside_noise"].map({True: "yes", False: "no"}),
        }
    )
    (out / "significance.md").write_text(md_table(sig_md), "utf-8")
    imb_path = res / "comparison" / "imbalance.csv"
    if imb_path.is_file():
        imb = pd.read_csv(imb_path)
        imb_md = pd.DataFrame(
            {
                "Weighting": imb["weighting"],
                "CV Top-1": imb["cv_top1"].map(pct),
                "CV macro F1": imb["cv_macro_f1"].map(f3),
                "CV log loss": imb["cv_log_loss"].map(lambda v: f"{v:.4f}"),
                "Test Top-1": imb["test_top1"].map(pct),
                "Test macro F1": imb["test_macro_f1"].map(f3),
                "Test precision": imb["test_precision"].map(f3),
                "Test recall": imb["test_recall"].map(f3),
                "Test log loss": imb["test_log_loss"].map(lambda v: f"{v:.4f}"),
            }
        )
        (out / "imbalance.md").write_text(md_table(imb_md), "utf-8")
        for _, r in imb.iterrows():
            w = r["weighting"]
            numbers.update(
                {
                    f"imb_{w}_cv_top1": pct(r["cv_top1"]),
                    f"imb_{w}_test_macro_f1": f3(r["test_macro_f1"]),
                    f"imb_{w}_test_recall": f3(r["test_recall"]),
                    f"imb_{w}_test_precision": f3(r["test_precision"]),
                    f"imb_{w}_test_log_loss": f"{r['test_log_loss']:.4f}",
                }
            )

    # tuning
    tdir = res / "tuning"
    if (tdir / "tuned_vs_untuned.csv").is_file():
        tv = pd.read_csv(tdir / "tuned_vs_untuned.csv")
        best = json.loads((tdir / "best_params.json").read_text("utf-8"))
        verdict = json.loads((tdir / "verdict.json").read_text("utf-8"))
        tv_md = pd.DataFrame(
            {
                "Model": ["untuned (defaults)", "tuned (Optuna TPE)"],
                "CV macro F1": [
                    f"{a:.4f} ± {b:.4f}"
                    for a, b in zip(tv["cv_macro_f1"], tv["cv_macro_f1_std"], strict=True)
                ],
                "CV Top-1": [
                    f"{100 * a:.2f} ± {100 * b:.2f}"
                    for a, b in zip(tv["cv_top1"], tv["cv_top1_std"], strict=True)
                ],
                "Test Top-1 [95% CI]": [
                    f"{100 * a:.2f} [{100 * lo:.1f}, {100 * hi:.1f}]"
                    for a, lo, hi in zip(
                        tv["test_top1"], tv["test_top1_lo"], tv["test_top1_hi"], strict=True
                    )
                ],
                "Test macro F1": tv["test_macro_f1"].map(lambda v: f"{v:.4f}"),
                "Test log loss": tv["test_log_loss"].map(lambda v: f"{v:.4f}"),
                "Inference ms / 1k rows": tv["inference_ms_per_1k_rows"].map(lambda v: f"{v:.2f}"),
                "Train s": tv["train_time_s"].map(lambda v: f"{v:.1f}"),
                "Optimisation cost": [
                    "-",
                    f"{tv['optimisation_cost_s'].iloc[1] / 60:.0f} min of summed trial time, {best['cost']['trials_total']} trials",
                ],
            }
        )
        (out / "tuned_vs_untuned.md").write_text(md_table(tv_md), "utf-8")
        params_md = pd.DataFrame(
            {
                "Hyperparameter": list(best["params"]),
                "Best value": [
                    f"{v:.4g}" if isinstance(v, float) else str(v) for v in best["params"].values()
                ],
            }
        )
        (out / "best_params.md").write_text(md_table(params_md), "utf-8")
        trials_df = pd.read_csv(tdir / "trials.csv")
        span = (
            pd.to_datetime(trials_df["datetime_complete"]).max()
            - pd.to_datetime(trials_df["datetime_start"]).min()
        )
        numbers["tune_span_minutes"] = f"{span.total_seconds() / 60:.0f}"
        u, t = tv.iloc[0], tv.iloc[1]
        numbers.update(
            {
                "tune_trials": best["cost"]["trials_total"],
                "tune_complete": best["cost"]["trials_complete"],
                "tune_pruned": best["cost"]["trials_pruned"],
                "tune_minutes": f"{best['cost']['search_wall_clock_s_all_trials'] / 60:.0f}",
                "untuned_cv_top1": pct(u["cv_top1"], 2),
                "tuned_cv_top1": pct(t["cv_top1"], 2),
                "untuned_test_top1": pct(u["test_top1"], 2),
                "tuned_test_top1": pct(t["test_top1"], 2),
                "untuned_cv_macro_f1": f"{u['cv_macro_f1']:.4f}",
                "tuned_cv_macro_f1": f"{t['cv_macro_f1']:.4f}",
                "untuned_test_macro_f1": f"{u['test_macro_f1']:.4f}",
                "tuned_test_macro_f1": f"{t['test_macro_f1']:.4f}",
                "untuned_test_log_loss": f"{u['test_log_loss']:.4f}",
                "tuned_test_log_loss": f"{t['test_log_loss']:.4f}",
                "untuned_infer_ms": f"{u['inference_ms_per_1k_rows']:.2f}",
                "tuned_infer_ms": f"{t['inference_ms_per_1k_rows']:.2f}",
                "tune_cv_delta_pp": f"{verdict['cv_top1_delta_pp']:+.2f}",
                "tune_test_delta_pp": f"{verdict['test_top1_delta_pp']:+.2f}",
                "tune_helped": "yes" if verdict["tuning_improved_cv_top1"] else "no",
                "final_params_source": verdict["final_params_source"],
            }
        )

    # decoding
    ddir = res / "decoding"
    if (ddir / "hmm_vs_classifier.csv").is_file():
        hv = pd.read_csv(ddir / "hmm_vs_classifier.csv")
        rows = []
        for _, r in hv.iterrows():
            rows.append(
                {
                    "Data": "student_test (final model)"
                    if r["split"] == "student_test"
                    else "train, out-of-fold",
                    "Decoder": "tuned" if r["decoder"] == "tuned" else "start config",
                    "Classifier-only accuracy": pct(r["clf_top1"], 2),
                    "Viterbi accuracy": pct(r["hmm_accuracy"], 2),
                    "Change (pp) [95% CI]": f"{r['delta_pp']:+.2f} [{json.loads(r['delta_ci_pp'])[0]:+.2f}, {json.loads(r['delta_ci_pp'])[1]:+.2f}]"
                    if isinstance(r["delta_ci_pp"], str)
                    else f"{r['delta_pp']:+.2f}",
                    "Trips better / worse": f"{r['trips_improved']} / {r['trips_worse']}",
                    "Continuity clf / Viterbi": f"{pct(r['clf_continuity'])} / {pct(r['hmm_continuity'])}",
                    "Route F1 clf / reconstructed": f"{r['clf_route_f1_mean']:.3f} / {r['recon_route_f1_mean']:.3f}",
                    "Edit similarity clf / reconstructed": f"{r['clf_route_edit_similarity_mean']:.3f} / {r['recon_route_edit_similarity_mean']:.3f}",
                }
            )
        (out / "hmm_vs_classifier.md").write_text(md_table(pd.DataFrame(rows)), "utf-8")
        for _, r in hv.iterrows():
            p = f"hmm_{r['split']}_{r['decoder']}"
            numbers.update(
                {
                    f"{p}_clf": pct(r["clf_top1"], 2),
                    f"{p}_acc": pct(r["hmm_accuracy"], 2),
                    f"{p}_acc_all": pct(r["hmm_accuracy_all_fixes"], 2),
                    f"{p}_clf_all": pct(r["clf_accuracy_all_fixes"], 2),
                    f"{p}_delta": f"{r['delta_pp']:+.2f}",
                    f"{p}_better": int(r["trips_improved"]),
                    f"{p}_worse": int(r["trips_worse"]),
                    f"{p}_trips": int(r["trips"]),
                    f"{p}_clf_cont": pct(r["clf_continuity"]),
                    f"{p}_cont": pct(r["hmm_continuity"]),
                    f"{p}_clf_route_f1": f"{r['clf_route_f1_mean']:.3f}",
                    f"{p}_route_f1": f"{r['recon_route_f1_mean']:.3f}",
                    f"{p}_clf_edit": f"{r['clf_route_edit_similarity_mean']:.3f}",
                    f"{p}_edit": f"{r['recon_route_edit_similarity_mean']:.3f}",
                    f"{p}_disconnected": int(r["disconnected_steps"]),
                    f"{p}_gap_resets": int(r["gap_resets"]),
                    f"{p}_ms_per_1k": f"{r['decode_ms_per_1k_fixes']:.0f}",
                    f"{p}_clf_err_rev": int(r["clf_err_reverse_direction"]),
                    f"{p}_err_rev": int(r["hmm_err_reverse_direction"]),
                    f"{p}_clf_err_adj": int(r["clf_err_adjacent_arc"]),
                    f"{p}_err_adj": int(r["hmm_err_adjacent_arc"]),
                    f"{p}_clf_err_other": int(r["clf_err_other_road"]),
                    f"{p}_err_other": int(r["hmm_err_other_road"]),
                    f"{p}_clf_errors": int(r["clf_errors"]),
                    f"{p}_errors": int(r["hmm_errors"]),
                }
            )
        tt = pd.read_csv(ddir / "student_test_trips_tuned.csv")
        per = pd.DataFrame(
            {
                "Trip": tt["trip_id"].astype(str).str.zfill(8),
                "Scored fixes": tt["scored_fixes"],
                "Classifier only": tt["clf_acc"].map(lambda v: pct(v, 1)),
                "Viterbi": tt["hmm_acc"].map(lambda v: pct(v, 1)),
                "Change (pp)": ((tt["hmm_acc"] - tt["clf_acc"]) * 100).map(lambda v: f"{v:+.1f}"),
                "Continuity clf / Viterbi": [
                    f"{pct(a)} / {pct(b)}"
                    for a, b in zip(tt["clf_continuity"], tt["hmm_continuity"], strict=True)
                ],
                "Disconnected steps": tt["disconnected_steps"],
                "Gap resets": tt["gap_resets"],
                "Viterbi errors: reverse / adjacent / other": [
                    f"{a} / {b} / {c}"
                    for a, b, c in zip(
                        tt["hmm_err_reverse_direction"],
                        tt["hmm_err_adjacent_arc"],
                        tt["hmm_err_other_road"],
                        strict=True,
                    )
                ],
            }
        )
        (out / "hmm_per_trip_student_test.md").write_text(md_table(per), "utf-8")
        ea_path = ddir / "error_analysis.json"
        if ea_path.is_file():
            ea = json.loads(ea_path.read_text("utf-8"))
            numbers.update(
                {
                    "ea_errors": ea["errors"],
                    "ea_reverse": ea["reverse"],
                    "ea_reverse_slow": ea["reverse_slow"],
                    "ea_reverse_moving": ea["reverse_moving"],
                    "ea_reverse_moving_pred_closer": ea["reverse_moving_pred_heading_closer"],
                    "ea_adjacent": ea["adjacent"],
                    "ea_other": ea["other"],
                    "ea_errors_slow": ea["errors_slow"],
                    "ea_scored_slow": f"{ea['scored_slow']:,}",
                    "ea_scored": f"{ea['scored']:,}",
                    "ea_slow_share_fixes": pct(ea["scored_slow"] / ea["scored"]),
                    "ea_slow_share_errors": pct(ea["errors_slow"] / ea["errors"], 0),
                    "ea_error_rate_slow": pct(ea["error_rate_slow"], 0),
                    "ea_error_rate_moving": pct(ea["error_rate_moving"]),
                }
            )
            eat = pd.read_csv(ddir / "error_analysis.csv", dtype={"trip_id": str})
            for _, r in eat.iterrows():
                numbers[f"ea_{r['trip_id']}_errors"] = int(r["errors"])
                numbers[f"ea_{r['trip_id']}_reverse"] = int(r["reverse"])
                numbers[f"ea_{r['trip_id']}_scored_slow"] = f"{int(r['scored_slow']):,}"
                numbers[f"ea_{r['trip_id']}_errors_slow"] = int(r["errors_slow"])
                numbers[f"ea_{r['trip_id']}_adjacent"] = int(r["adjacent"])
        dec = json.loads((ddir / "decoder_config.json").read_text("utf-8"))
        prm = dec["params"]
        numbers.update(
            {
                "dec_beta": f"{prm['beta_m']:.1f}",
                "dec_sigma": f"{prm['sigma_m']:.1f}",
                "dec_dist_w": f"{prm['distance_weight']:.2f}",
                "dec_penalty": f"{prm['disconnected_log_penalty']:.1f}",
                "dec_gap": f"{prm['gap_reset_s']:.0f}",
                "dec_factor": f"{prm['max_route_factor']:.2f}",
                "dec_slack": f"{prm['route_slack_m']:.0f}",
                "dec_trials": dec["tuning"]["trials"],
                "dec_start_acc": pct(dec["tuning"]["start_config_accuracy"], 2),
                "dec_best_acc": pct(dec["tuning"]["train_oof_accuracy"], 2),
            }
        )
        dec_md = pd.DataFrame(
            {
                "Parameter": list(prm),
                "Value": [f"{v:.4g}" if isinstance(v, float) else v for v in prm.values()],
            }
        )
        (out / "decoder_params.md").write_text(md_table(dec_md), "utf-8")

    # API run
    api_sum = res / "api_runs" / "summary.json"
    if api_sum.is_file():
        a = json.loads(api_sum.read_text("utf-8"))
        numbers.update(
            {
                "api_requests": a["requests"],
                "api_ok": a["ok"],
                "api_latency_median_ms": f"{a['latency_ms_median']:.0f}",
                "api_latency_max_ms": f"{a['latency_ms_max']:.0f}",
                "api_accuracy": pct(a["pooled_accuracy"], 2),
                "api_host": a["base_url_kind"],
            }
        )
        log_lines = (res / "api_runs" / "server.log").read_text("utf-8").strip().splitlines()
        predict_lines = [ln for ln in log_lines if '"/predict"' in ln and '"status": 200' in ln]
        (out / "api_log_example.md").write_text(
            "```text\n" + predict_lines[-1] + "\n```\n", "utf-8"
        )
        (out / "api_runs.md").write_text(md_table(pd.DataFrame(a["per_trip"])), "utf-8")

    # Stage durations from the latest successful run log of each stage.
    for log_path in sorted((res / "logs").glob("*.json")):
        rec = json.loads(log_path.read_text("utf-8"))
        if rec.get("status") == "ok":
            numbers[f"stage_{rec['stage']}_minutes"] = f"{rec['duration_s'] / 60:.0f}"
    if "hmm_student_test_tuned_acc" in numbers:
        hv_t = hv[(hv["split"] == "student_test") & (hv["decoder"] == "tuned")].iloc[0]
        lo, hi = json.loads(hv_t["delta_ci_pp"])
        numbers["hmm_student_test_tuned_ci"] = f"[{lo:+.2f}, {hi:+.2f}]"
        numbers["trip77_hmm_acc"] = pct(
            float(tt.loc[tt["trip_id"].astype(int) == 77, "hmm_acc"].iloc[0])
        )
    if "tuned_infer_ms" in numbers:
        numbers["tuned_infer_slowdown"] = (
            f"{tv.iloc[1]['inference_ms_per_1k_rows'] / tv.iloc[0]['inference_ms_per_1k_rows']:.0f}"
        )
    if api_sum.is_file():
        big = max(a["per_trip"], key=lambda r: r["fixes"])
        numbers["api_biggest_trip_fixes"] = f"{big['fixes']:,}"
        numbers["api_biggest_trip_ms"] = f"{big['server_ms']:.0f}"
    (out / "numbers.json").write_text(json.dumps(numbers, indent=2, default=str), "utf-8")
    print(f"wrote {len(list(out.glob('*.md')))} tables and {len(numbers)} named numbers to {out}")


if __name__ == "__main__":
    main()
