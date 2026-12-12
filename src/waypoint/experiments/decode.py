"""HMM/Viterbi decoding, decoder tuning and classifier-vs-HMM comparison.

Decoder parameters are tuned on the 80 training trips using out-of-fold
classifier probabilities (each trip scored by a model that never saw it),
then checked on student_test with the final model.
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
import optuna
import pandas as pd
from joblib import Parallel, delayed

from waypoint.config import Config, HMMConfig
from waypoint.context import TripContext
from waypoint.dataset import load_split
from waypoint.hmm import EVENT_DISCONNECTED, EVENT_GAP_RESET, Lattice, build_lattice, viterbi
from waypoint.inference import DECODER_FILE, TrainedModel, classifier_argmax
from waypoint.metrics import continuity, paired_bootstrap_diff, route_metrics
from waypoint.reference import load_route
from waypoint.runlog import run_stage
from waypoint.viz.maps import COLORS, Layer, MapSpec, PointLayer, build_map, save_map, screenshot

log = logging.getLogger(__name__)

# Lattices for tuning are built with generous limits; each trial then applies
# its own (tighter or equal) limits inside Viterbi.
BUILD_LIMITS = {"max_route_factor": 6.0, "route_slack_m": 200.0, "gap_reset_s": 900.0}

TUNED_KEYS = [
    "beta_m",
    "distance_weight",
    "sigma_m",
    "disconnected_log_penalty",
    "gap_reset_s",
    "max_route_factor",
    "route_slack_m",
]


def _build_trip(
    directory: Path,
    trip_id: str,
    table: pd.DataFrame,
    prob: np.ndarray,
    cfg: Config,
    hmm_cfg: HMMConfig,
) -> tuple[str, Lattice]:
    ctx = TripContext.load(directory, trip_id, cfg)
    lat = build_lattice(ctx, table.reset_index(drop=True), prob, hmm_cfg)
    return trip_id, lat.detached()


def build_lattices(
    directory: Path,
    table: pd.DataFrame,
    prob: np.ndarray,
    cfg: Config,
    hmm_cfg: HMMConfig,
    trips: list[str],
) -> dict[str, Lattice]:
    groups = table.groupby("trip_id").indices
    jobs = (
        delayed(_build_trip)(directory, t, table.iloc[groups[t]], prob[groups[t]], cfg, hmm_cfg)
        for t in trips
    )
    return dict(Parallel(n_jobs=-1)(jobs))


def decode_accuracy(
    lattices: dict[str, Lattice], fixes: pd.DataFrame, hmm_cfg: HMMConfig
) -> tuple[int, int]:
    correct = total = 0
    for trip_id, lat in lattices.items():
        f = fixes[fixes["trip_id"] == trip_id]
        arcs = viterbi(lat, hmm_cfg, reconstruct=False).arcs
        mask = f["reliable"].to_numpy()
        correct += int((arcs[mask] == f["ref_arc"].to_numpy()[mask]).sum())
        total += int(mask.sum())
    return correct, total


def tune_decoder(
    cfg: Config, lattices: dict[str, Lattice], fixes: pd.DataFrame, out: Path
) -> dict[str, Any]:
    base = cfg.hmm

    def params(trial: optuna.Trial) -> dict[str, float]:
        return {
            "beta_m": trial.suggest_float("beta_m", 0.5, 50.0, log=True),
            "distance_weight": trial.suggest_float("distance_weight", 0.0, 2.0),
            "sigma_m": trial.suggest_float("sigma_m", 3.0, 30.0, log=True),
            "disconnected_log_penalty": trial.suggest_float(
                "disconnected_log_penalty", -80.0, -3.0
            ),
            "gap_reset_s": trial.suggest_float(
                "gap_reset_s", 10.0, BUILD_LIMITS["gap_reset_s"], log=True
            ),
            "max_route_factor": trial.suggest_float(
                "max_route_factor", 1.2, BUILD_LIMITS["max_route_factor"]
            ),
            "route_slack_m": trial.suggest_float(
                "route_slack_m", 10.0, BUILD_LIMITS["route_slack_m"]
            ),
        }

    def objective(trial: optuna.Trial) -> float:
        c, n = decode_accuracy(lattices, fixes, base.model_copy(update=params(trial)))
        return c / n

    storage = f"sqlite:///{(out / 'decoder_optuna.db').as_posix()}"
    study = optuna.create_study(
        study_name="decoder_train_oof",
        storage=storage,
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=cfg.seed),
    )
    # Trial 0 is the hand-set starting configuration, so the search can only improve on it.
    if not study.trials:
        study.enqueue_trial({k: getattr(base, k) for k in TUNED_KEYS})
    remaining = base.decoder_trials - len([t for t in study.trials if t.state.is_finished()])
    t0 = time.time()
    if remaining > 0:
        study.optimize(objective, n_trials=remaining)
    study.trials_dataframe().to_csv(out / "decoder_trials.csv", index=False)
    best = dict(study.best_params)
    start = study.trials[0].value
    return {
        "params": best,
        "train_oof_accuracy": study.best_value,
        "start_config_accuracy": start,
        "trials": len(study.trials),
        "search_s_this_run": time.time() - t0,
    }


def _classify_errors(pred: np.ndarray, ref: np.ndarray, mask: np.ndarray, net) -> dict[str, int]:
    wrong = mask & (pred != ref)
    p, r = pred[wrong], ref[wrong]
    unmatched = p < 0
    p_ok, r_ok = np.where(unmatched, 0, p), r
    twin = ~unmatched & (net.twin[r_ok] == p_ok)
    share = (
        ~unmatched
        & ~twin
        & (
            (net.arc_to[p_ok] == net.arc_from[r_ok])
            | (net.arc_to[r_ok] == net.arc_from[p_ok])
            | (net.arc_from[p_ok] == net.arc_from[r_ok])
            | (net.arc_to[p_ok] == net.arc_to[r_ok])
        )
    )
    return {
        "errors": int(wrong.sum()),
        "err_reverse_direction": int(twin.sum()),
        "err_adjacent_arc": int(share.sum()),
        "err_other_road": int((~unmatched & ~twin & ~share).sum()),
        "err_unmatched": int(unmatched.sum()),
    }


def evaluate_trip(
    directory: Path,
    trip_id: str,
    table: pd.DataFrame,
    prob: np.ndarray,
    fixes: pd.DataFrame,
    cfg: Config,
    hmm_cfg: HMMConfig,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Full inference-path decode of one trip plus every comparison metric."""
    ctx = TripContext.load(directory, trip_id, cfg)
    table = table.reset_index(drop=True)
    t0 = time.perf_counter()
    lattice = build_lattice(ctx, table, prob, hmm_cfg)
    decoded = viterbi(lattice, hmm_cfg)
    decode_ms = (time.perf_counter() - t0) * 1000
    clf = classifier_argmax(table, prob, ctx.trip.n_obs)
    hmm = decoded.arcs
    ref = fixes["ref_arc"].to_numpy()
    mask = fixes["reliable"].to_numpy()
    route = load_route(directory, trip_id, ctx.network.n_arcs)
    net = ctx.network
    cc = cfg.continuity
    c_clf, pairs = continuity(clf, ctx.t, net, ctx.paths, cc.max_speed_mps, cc.slack_m)
    c_hmm, _ = continuity(hmm, ctx.t, net, ctx.paths, cc.max_speed_mps, cc.slack_m)
    recon = [a for seg in decoded.route_segments for a in seg]
    rm_clf = route_metrics(clf.tolist(), route)
    rm_hmm = route_metrics(hmm.tolist(), route)
    rm_rec = route_metrics(recon, route)
    events = decoded.counts()
    row: dict[str, Any] = {
        "trip_id": trip_id,
        "fixes": int(ctx.trip.n_obs),
        "scored_fixes": int(mask.sum()),
        "clf_correct": int((clf[mask] == ref[mask]).sum()),
        "hmm_correct": int((hmm[mask] == ref[mask]).sum()),
        "clf_correct_all": int((clf == ref).sum()),
        "hmm_correct_all": int((hmm == ref).sum()),
        "clf_continuity": c_clf,
        "hmm_continuity": c_hmm,
        "pairs": pairs,
        "route_segments": len(decoded.route_segments),
        "disconnected_steps": events.get(EVENT_DISCONNECTED, 0),
        "gap_resets": events.get(EVENT_GAP_RESET, 0),
        "decode_ms": decode_ms,
        **{f"clf_{k}": v for k, v in rm_clf.items()},
        **{f"hmm_{k}": v for k, v in rm_hmm.items()},
        **{f"recon_{k}": v for k, v in rm_rec.items()},
        **{f"clf_{k}": v for k, v in _classify_errors(clf, ref, mask, net).items()},
        **{f"hmm_{k}": v for k, v in _classify_errors(hmm, ref, mask, net).items()},
    }
    for k in ("clf", "hmm"):
        row[f"{k}_acc"] = row[f"{k}_correct"] / max(1, row["scored_fixes"])
    per_fix = pd.DataFrame(
        {
            "trip_id": trip_id,
            "obs": np.arange(ctx.trip.n_obs),
            "ref_arc": ref,
            "reliable": mask,
            "clf_arc": clf,
            "hmm_arc": hmm,
            "event": decoded.events,
        }
    )
    return row, per_fix


def evaluate_split(
    directory: Path,
    table: pd.DataFrame,
    prob: np.ndarray,
    fixes: pd.DataFrame,
    cfg: Config,
    hmm_cfg: HMMConfig,
    trips: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    tg = table.groupby("trip_id").indices
    fg = fixes.groupby("trip_id").indices
    res = Parallel(n_jobs=-1)(
        delayed(evaluate_trip)(
            directory,
            t,
            table.iloc[tg[t]],
            prob[tg[t]],
            fixes.iloc[fg[t]].reset_index(drop=True),
            cfg,
            hmm_cfg,
        )
        for t in trips
    )
    return pd.DataFrame([r[0] for r in res]), pd.concat([r[1] for r in res], ignore_index=True)


def summarise(trips: pd.DataFrame, split: str, cfg: Config) -> dict[str, Any]:
    w = trips["scored_fixes"]
    d, lo, hi = paired_bootstrap_diff(
        trips["hmm_acc"], trips["clf_acc"], w, cfg.cv.bootstrap_resamples, cfg.seed
    )
    s = {
        "split": split,
        "trips": len(trips),
        "scored_fixes": int(w.sum()),
        "clf_top1": float(trips["clf_correct"].sum() / w.sum()),
        "hmm_accuracy": float(trips["hmm_correct"].sum() / w.sum()),
        "clf_accuracy_all_fixes": float(trips["clf_correct_all"].sum() / trips["fixes"].sum()),
        "hmm_accuracy_all_fixes": float(trips["hmm_correct_all"].sum() / trips["fixes"].sum()),
        "delta_pp": d * 100,
        "delta_ci_pp": [lo * 100, hi * 100],
        "trips_improved": int((trips["hmm_acc"] > trips["clf_acc"]).sum()),
        "trips_worse": int((trips["hmm_acc"] < trips["clf_acc"]).sum()),
        "clf_continuity": float(np.average(trips["clf_continuity"], weights=trips["pairs"])),
        "hmm_continuity": float(np.average(trips["hmm_continuity"], weights=trips["pairs"])),
        "disconnected_steps": int(trips["disconnected_steps"].sum()),
        "gap_resets": int(trips["gap_resets"].sum()),
        "decode_ms_per_1k_fixes": float(trips["decode_ms"].sum() / trips["fixes"].sum() * 1000),
    }
    for k in ("route_f1", "route_edit_similarity", "route_precision", "route_recall"):
        for p in ("clf", "hmm", "recon"):
            s[f"{p}_{k}_mean"] = float(trips[f"{p}_{k}"].mean())
    for p in ("clf", "hmm"):
        for k in (
            "errors",
            "err_reverse_direction",
            "err_adjacent_arc",
            "err_other_road",
            "err_unmatched",
        ):
            s[f"{p}_{k}"] = int(trips[f"{p}_{k}"].sum())
    return s


def run(cfg: Config) -> None:
    out = cfg.results_dir / "decoding"
    out.mkdir(parents=True, exist_ok=True)
    with run_stage("decode", cfg) as rec:
        train, test = load_split(cfg, "train"), load_split(cfg, "student_test")
        oof = np.load(cfg.results_dir / "tuning" / "oof_final.npy").astype(np.float64)
        if np.isnan(oof).any():
            raise ValueError("out-of-fold probabilities contain NaN; rerun the tune stage")
        usable = sorted(train.fixes.loc[train.fixes["trip_usable"], "trip_id"].unique())

        build_cfg = cfg.hmm.model_copy(update=BUILD_LIMITS)
        t0 = time.time()
        lattices = build_lattices(cfg.train_dir, train.table, oof, cfg, build_cfg, usable)
        build_s = time.time() - t0
        tuned = tune_decoder(cfg, lattices, train.fixes, out)
        tuned["lattice_build_s"] = build_s
        tuned_cfg = cfg.hmm.model_copy(update=tuned["params"])
        decoder = {
            "params": {
                k: getattr(tuned_cfg, k) for k in HMMConfig.model_fields if k != "decoder_trials"
            },
            "tuning": tuned,
        }
        cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
        (cfg.artifacts_dir / DECODER_FILE).write_text(json.dumps(decoder, indent=2), "utf-8")
        (out / "decoder_config.json").write_text(json.dumps(decoder, indent=2), "utf-8")

        model = TrainedModel.load(cfg.artifacts_dir)
        test_prob = model.predict_proba(test.table)
        test_trips = sorted(test.fixes["trip_id"].unique())
        summaries = []
        for label, hcfg in (("start_config", cfg.hmm), ("tuned", tuned_cfg)):
            tr_rows, _ = evaluate_split(
                cfg.train_dir, train.table, oof, train.fixes, cfg, hcfg, usable
            )
            te_rows, te_fix = evaluate_split(
                cfg.dev_dir, test.table, test_prob, test.fixes, cfg, hcfg, test_trips
            )
            tr_rows.to_csv(out / f"train_oof_trips_{label}.csv", index=False)
            te_rows.to_csv(out / f"student_test_trips_{label}.csv", index=False)
            summaries.append({"decoder": label, **summarise(tr_rows, "train_oof", cfg)})
            summaries.append({"decoder": label, **summarise(te_rows, "student_test", cfg)})
            if label == "tuned":
                te_fix.to_parquet(out / "student_test_fixes_tuned.parquet", index=False)
                final_test, final_train = te_rows, tr_rows
        pd.DataFrame(summaries).to_csv(out / "hmm_vs_classifier.csv", index=False)
        (out / "hmm_vs_classifier.json").write_text(json.dumps(summaries, indent=2), "utf-8")
        rec.extra["summaries"] = summaries

        _plots(final_test, final_train, out)
        _maps(cfg, final_test, te_fix, test.table, test_prob, tuned_cfg, out)


def _plots(test_rows: pd.DataFrame, train_rows: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, rows, title in (
        (axes[0], test_rows, "student_test (final model)"),
        (axes[1], train_rows, "train trips (out-of-fold probabilities)"),
    ):
        r = rows.assign(delta=(rows["hmm_acc"] - rows["clf_acc"]) * 100).sort_values("delta")
        colors = np.where(r["delta"] > 0, "#ea580c", np.where(r["delta"] < 0, "#2563eb", "#9ca3af"))
        ax.bar(range(len(r)), r["delta"], color=colors)
        if len(r) <= 12:
            ax.set_xticks(range(len(r)), r["trip_id"], rotation=60, fontsize=8)
        else:
            ax.set_xticks([])
        ax.axhline(0, color="black", lw=0.8)
        ax.set(
            title=f"HMM minus classifier-only accuracy per trip, {title}",
            ylabel="pp",
            xlabel="trip (sorted)",
        )
    fig.tight_layout()
    fig.savefig(out / "per_trip_delta.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    t = test_rows
    width = 0.38
    x = np.arange(len(t))
    axes[0].bar(x - width / 2, t["clf_acc"], width, label="classifier only", color="#9ca3af")
    axes[0].bar(x + width / 2, t["hmm_acc"], width, label="classifier + Viterbi", color="#ea580c")
    axes[0].set_xticks(x, t["trip_id"], rotation=60, fontsize=8)
    axes[0].set(
        title="Pointwise accuracy, student_test",
        ylim=(min(t["clf_acc"].min(), t["hmm_acc"].min()) - 0.05, 1),
    )
    axes[0].legend(fontsize=8)
    axes[1].bar(x - width / 2, t["clf_continuity"], width, color="#9ca3af")
    axes[1].bar(x + width / 2, t["hmm_continuity"], width, color="#ea580c")
    axes[1].set_xticks(x, t["trip_id"], rotation=60, fontsize=8)
    axes[1].set(
        title="Route continuity, student_test",
        ylim=(min(t["clf_continuity"].min(), t["hmm_continuity"].min()) - 0.05, 1),
    )
    cats = ["err_reverse_direction", "err_adjacent_arc", "err_other_road", "err_unmatched"]
    clf_e = [t[f"clf_{c}"].sum() for c in cats]
    hmm_e = [t[f"hmm_{c}"].sum() for c in cats]
    xc = np.arange(len(cats))
    axes[2].bar(xc - width / 2, clf_e, width, color="#9ca3af", label="classifier only")
    axes[2].bar(xc + width / 2, hmm_e, width, color="#ea580c", label="classifier + Viterbi")
    axes[2].set_xticks(xc, ["reverse\ndirection", "adjacent\narc", "other\nroad", "unmatched"])
    axes[2].set(title="Error types on scored fixes, student_test", ylabel="fixes")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "hmm_vs_classifier.png", dpi=150)
    plt.close(fig)


def _maps(
    cfg: Config,
    rows: pd.DataFrame,
    fixes: pd.DataFrame,
    table: pd.DataFrame,
    prob: np.ndarray,
    hmm_cfg: HMMConfig,
    out: Path,
) -> None:
    r = rows.assign(delta=rows["hmm_acc"] - rows["clf_acc"])
    picks = {
        "best_gain": r.sort_values("delta").iloc[-1]["trip_id"],
        "least_gain": r.sort_values("delta").iloc[0]["trip_id"],
        "typical": r.sort_values("hmm_acc").iloc[len(r) // 2]["trip_id"],
    }
    made = {}
    for label, tid in picks.items():
        if tid in made.values():
            continue
        ctx = TripContext.load(cfg.dev_dir, tid, cfg)
        mask = table["trip_id"].to_numpy() == tid
        tab = table.loc[mask].reset_index(drop=True)
        decoded = viterbi(build_lattice(ctx, tab, prob[mask], hmm_cfg), hmm_cfg)
        f = fixes[fixes["trip_id"] == tid]
        route = load_route(cfg.dev_dir, tid, ctx.network.n_arcs)
        wrong = np.flatnonzero(
            f["reliable"].to_numpy() & (f["hmm_arc"].to_numpy() != f["ref_arc"].to_numpy())
        )
        disc = np.flatnonzero(f["event"].to_numpy() == EVENT_DISCONNECTED)
        row = r[r["trip_id"] == tid].iloc[0]
        spec = MapSpec(
            title=(
                f"Trip {tid} (student_test): classifier {row['clf_acc']:.1%}, "
                f"Viterbi {row['hmm_acc']:.1%}"
            ),
            line_layers=[
                Layer(
                    "Reference route (.route)",
                    COLORS["reference"],
                    route.tolist(),
                    weight=8,
                    opacity=0.6,
                ),
                Layer(
                    "Predicted route (Viterbi)",
                    COLORS["predicted"],
                    [a for seg in decoded.route_segments for a in [*seg, -1]],
                    weight=4,
                ),
                Layer(
                    "Classifier-only picks",
                    COLORS["classifier"],
                    f["clf_arc"].tolist(),
                    weight=3,
                    show=False,
                ),
            ],
            point_layers=[
                PointLayer(
                    "Fixes where Viterbi disagrees with reference",
                    COLORS["error"],
                    wrong,
                    radius=4,
                    tooltips=[
                        f"fix {i}: predicted arc {f['hmm_arc'].iloc[i]}, reference {f['ref_arc'].iloc[i]}"
                        for i in wrong
                    ],
                ),
                PointLayer(
                    "Disconnected transitions", "#111827", disc, radius=6, show=bool(len(disc))
                ),
            ],
        )
        html = save_map(build_map(ctx, spec), out / "maps" / f"{label}_{tid}.html")
        made[label] = tid
        try:
            screenshot(html, html.with_suffix(".png"))
        except Exception as exc:
            log.warning("screenshot failed for %s: %s", html.name, exc)
    (out / "maps" / "index.json").write_text(json.dumps(made, indent=2), "utf-8")
