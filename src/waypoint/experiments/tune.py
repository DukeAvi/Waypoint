"""Bayesian optimisation (Optuna TPE) of the selected model.

Objective: mean observation-level Top-1 over the same five trip-grouped folds
of the 80 training trips used in the comparison. student_test plays no part
in the search. A median pruner stops trials whose running fold mean is
clearly behind after the first folds.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd

from waypoint.config import Config
from waypoint.context import TripContext
from waypoint.dataset import load_split
from waypoint.features import features_for_groups
from waypoint.inference import TrainedModel
from waypoint.metrics import per_trip_stats, pooled
from waypoint.models import get_spec
from waypoint.runlog import run_stage
from waypoint.training import fit, load_or_make_folds, predict

log = logging.getLogger(__name__)

# Constructor argument that sets each model's thread count, for parallel trials.
THREAD_PARAM = {
    "xgboost": "n_jobs",
    "lightgbm": "n_jobs",
    "random_forest": "n_jobs",
    "extra_trees": "n_jobs",
    "catboost": "thread_count",
}


def search_space(name: str, trial: optuna.Trial) -> dict[str, Any]:
    if name == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000, log=True),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 500, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        }
    if name == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000, log=True),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 50, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "gamma": trial.suggest_float("gamma", 1e-3, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
    if name == "catboost":
        return {
            "iterations": trial.suggest_int("iterations", 200, 1000, log=True),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
            "depth": trial.suggest_int("depth", 4, 10),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 0.5, 30, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.1, 10, log=True),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 2.0),
        }
    if name == "hist_gb":
        return {
            "max_iter": trial.suggest_int("max_iter", 100, 1000, log=True),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 255, log=True),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 500, log=True),
            "l2_regularization": trial.suggest_float("l2_regularization", 1e-4, 10, log=True),
            "early_stopping": False,
        }
    if name in ("random_forest", "extra_trees"):
        return {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300, log=True),
            "max_depth": trial.suggest_int("max_depth", 8, 32),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 50, log=True),
            "max_features": trial.suggest_float("max_features", 0.2, 0.9),
        }
    if name in ("mlp_shallow", "mlp_deep"):
        width = trial.suggest_categorical("width", [32, 64, 128, 256])
        depth = trial.suggest_int("depth", 1, 4)
        return {
            "hidden_layer_sizes": tuple(max(8, width // (2**i)) for i in range(depth)),
            "alpha": trial.suggest_float("alpha", 1e-6, 1e-2, log=True),
            "learning_rate_init": trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
            "max_epochs": 25,
            "patience": 3,
        }
    raise ValueError(f"No search space defined for {name}")


def run(cfg: Config) -> None:
    out = cfg.results_dir / "tuning"
    out.mkdir(parents=True, exist_ok=True)
    selection = json.loads((cfg.results_dir / "comparison" / "selection.json").read_text("utf-8"))
    name = selection["model"]
    spec = get_spec(name)
    with run_stage("tune", cfg, model=name) as rec:
        train, test = load_split(cfg, "train"), load_split(cfg, "student_test")
        folds = load_or_make_folds(cfg.results_dir / "folds.json", train.groups, cfg.cv.n_splits)
        features = features_for_groups(cfg.features.groups)
        seed = cfg.cv.seeds[0]
        trips = train.table["trip_id"].to_numpy()

        thread_key = THREAD_PARAM.get(name)
        threads = (
            {thread_key: cfg.tuning.threads_per_trial}
            if thread_key and cfg.tuning.parallel_trials > 1
            else {}
        )

        def objective(trial: optuna.Trial) -> float:
            params = {**search_space(name, trial), **threads}
            scores, lls, f1s, secs = [], [], [], 0.0
            for k, val in enumerate(folds):
                va = np.isin(trips, val)
                est, s = fit(spec, params, train.table.loc[~va], features, seed)
                secs += s
                p, _ = predict(est, train.table.loc[va], features)
                m = pooled(per_trip_stats(train.table.loc[va], p))
                scores.append(m["top1"])
                lls.append(m["log_loss"])
                f1s.append(m["macro_f1"])
                trial.report(float(np.mean(scores)), k)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            trial.set_user_attr("cv_top1_std", float(np.std(scores, ddof=1)))
            trial.set_user_attr("cv_log_loss", float(np.mean(lls)))
            trial.set_user_attr("cv_macro_f1", float(np.mean(f1s)))
            trial.set_user_attr("fit_seconds", secs)
            return float(np.mean(scores))

        storage = f"sqlite:///{(out / 'optuna.db').as_posix()}"
        study = optuna.create_study(
            study_name=f"{name}_cv_top1",
            storage=storage,
            load_if_exists=True,
            direction="maximize",
            sampler=optuna.samplers.TPESampler(
                seed=cfg.seed, n_startup_trials=12, multivariate=True
            ),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1),
        )
        # A trial left RUNNING by an interrupted run would never finish: mark it failed.
        for t in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)):
            study._storage.set_trial_state_values(t._trial_id, optuna.trial.TrialState.FAIL)
            log.warning("marked interrupted trial %d as FAIL", t.number)
        done = len(
            [
                t
                for t in study.trials
                if t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
            ]
        )
        t0 = time.time()
        if done < cfg.tuning.n_trials:
            study.optimize(
                objective,
                n_trials=cfg.tuning.n_trials - done,
                timeout=cfg.tuning.timeout_s,
                n_jobs=cfg.tuning.parallel_trials,
            )
        search_s = time.time() - t0

        trials = study.trials_dataframe()
        trials = trials[trials["state"] != "FAIL"]
        trials.to_csv(out / "trials.csv", index=False)
        complete = trials[trials["state"] == "COMPLETE"]
        best_params = {**search_space(name, optuna.trial.FixedTrial(study.best_params))}
        cost = {
            "trials_total": len(trials),
            "trials_complete": len(complete),
            "trials_pruned": int((trials["state"] == "PRUNED").sum()),
            "search_wall_clock_s_this_run": search_s,
            "search_wall_clock_s_all_trials": float(
                (
                    pd.to_datetime(trials["datetime_complete"])
                    - pd.to_datetime(trials["datetime_start"])
                )
                .dt.total_seconds()
                .sum()
            ),
        }
        best = {
            "model": name,
            "best_cv_top1_in_search": study.best_value,
            "best_trial": study.best_trial.number,
            "params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in best_params.items()},
            "cost": cost,
        }
        (out / "best_params.json").write_text(json.dumps(best, indent=2), "utf-8")
        _plots(study, out)

        # Untuned vs tuned on identical folds, seeds and metrics.
        from waypoint.experiments.compare import evaluate_model

        contexts = {
            t: TripContext.load(cfg.dev_dir, t, cfg) for t in test.fixes["trip_id"].unique()
        }
        probe = json.loads((cfg.results_dir / "comparison" / "probe_trips.json").read_text("utf-8"))
        untuned = json.loads(
            (cfg.results_dir / "comparison" / "models" / f"{name}.json").read_text("utf-8")
        )
        tuned, extras = evaluate_model(
            name, cfg, train, test, folds, features, contexts, probe, best_params
        )
        tuned["model"] = f"{name}_tuned"
        compare_cols = [
            "model",
            "cv_macro_f1",
            "cv_macro_f1_std",
            "cv_top1",
            "cv_top1_std",
            "cv_log_loss",
            "test_top1",
            "test_top1_lo",
            "test_top1_hi",
            "test_macro_f1",
            "test_macro_f1_lo",
            "test_macro_f1_hi",
            "test_log_loss",
            "test_continuity",
            "inference_ms_per_1k_rows",
            "train_time_s",
            "config",
        ]
        tvu = pd.DataFrame(
            [{k: untuned.get(k) for k in compare_cols}, {k: tuned.get(k) for k in compare_cols}]
        )
        tvu["optimisation_cost_s"] = [0.0, cost["search_wall_clock_s_all_trials"]]
        tvu.to_csv(out / "tuned_vs_untuned.csv", index=False)
        if extras["history"]:
            pd.DataFrame(extras["history"]).to_csv(out / "tuned_history.csv", index=False)

        tuning_helped = tuned["cv_top1"] > untuned["cv_top1"]
        final_params = best_params if tuning_helped else {**spec.defaults}
        verdict = {
            "tuning_improved_cv_top1": bool(tuning_helped),
            "cv_top1_delta_pp": (tuned["cv_top1"] - untuned["cv_top1"]) * 100,
            "test_top1_delta_pp": (tuned["test_top1"] - untuned["test_top1"]) * 100,
            "final_params_source": "tuned" if tuning_helped else "untuned defaults",
            "decided_on": "CV Top-1 on training trips only",
        }
        (out / "verdict.json").write_text(json.dumps(verdict, indent=2), "utf-8")

        # Out-of-fold probabilities of the final configuration for decoder tuning.
        oof = np.full(len(train.table), np.nan, dtype=np.float32)
        for val in folds:
            va = np.isin(trips, val)
            est, _ = fit(spec, final_params, train.table.loc[~va], features, seed)
            oof[va], _ = predict(est, train.table.loc[va], features)
        np.save(out / "oof_final.npy", oof)

        est, secs = fit(spec, final_params, train.table, features, seed)
        meta = {
            "model": name,
            "family": spec.family,
            "params": {
                k: (list(v) if isinstance(v, tuple) else v) for k, v in final_params.items()
            },
            "params_source": verdict["final_params_source"],
            "seed": seed,
            "trained_on": "all reliable candidate rows of the 80 training trips",
            "train_rows": int(train.table["reliable"].sum()),
            "fit_seconds": secs,
            "candidates": cfg.candidates.model_dump(),
            "features_config": cfg.features.model_dump(),
        }
        TrainedModel(est, features, meta).save(cfg.artifacts_dir)
        rec.extra.update(best=best, verdict=verdict)


def _plots(study: optuna.Study, out) -> None:
    df = study.trials_dataframe()
    done = df[df["state"] == "COMPLETE"].sort_values("number")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(done["number"], done["value"], s=18, color="#9ca3af", label="completed trial")
    ax.plot(done["number"], done["value"].cummax(), color="#ea580c", lw=2, label="best so far")
    pruned = df[df["state"] == "PRUNED"]
    if len(pruned):
        ax.scatter(
            pruned["number"],
            [done["value"].min()] * len(pruned),
            marker="x",
            s=14,
            color="#d1d5db",
            label="pruned (plotted at floor)",
        )
    ax.set(
        xlabel="trial",
        ylabel="CV Top-1 (5 trip-grouped folds)",
        title="Optuna TPE optimisation history",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "optimisation_history.png", dpi=150)
    plt.close(fig)

    try:
        imp = optuna.importance.get_param_importances(study)
    except (RuntimeError, ValueError) as exc:
        log.warning("parameter importance unavailable: %s", exc)
        return
    pd.Series(imp, name="importance").to_csv(out / "param_importance.csv")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    names = list(imp)[::-1]
    ax.barh(names, [imp[n] for n in names], color="#ea580c")
    ax.set(xlabel="fANOVA importance", title="Hyperparameter importance (completed trials)")
    fig.tight_layout()
    fig.savefig(out / "param_importance.png", dpi=150)
    plt.close(fig)
