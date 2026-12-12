"""Trip-grouped cross-validation and refitting, shared by every experiment.

Training rows are candidate rows of fixes with a reliable reference label.
Folds are fixed GroupKFold splits over trip ids and are written to
results/folds.json so every experiment uses the same five splits.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from waypoint.dataset import SplitData
from waypoint.metrics import per_trip_stats, pooled
from waypoint.models import ModelSpec, fit_model, iteration_history


def make_folds(trip_ids: np.ndarray, n_splits: int) -> list[list[str]]:
    """Validation trip lists for each fold (GroupKFold over unique trips)."""
    trips = np.unique(trip_ids)
    gkf = GroupKFold(n_splits=n_splits)
    return [sorted(trips[va].tolist()) for _, va in gkf.split(trips, groups=trips)]


def load_or_make_folds(path: Path, trip_ids: np.ndarray, n_splits: int) -> list[list[str]]:
    trips = sorted(np.unique(trip_ids).tolist())
    if path.is_file():
        folds = json.loads(path.read_text("utf-8"))["validation_trips"]
        if sorted(t for f in folds for t in f) == trips and len(folds) == n_splits:
            return folds
    folds = make_folds(np.asarray(trips), n_splits)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"n_splits": n_splits, "validation_trips": folds}, indent=2), "utf-8"
    )
    return folds


def training_rows(table: pd.DataFrame, max_rows: int | None, seed: int) -> np.ndarray:
    idx = np.flatnonzero(table["reliable"].to_numpy())
    if max_rows is not None and idx.size > max_rows:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(idx, size=max_rows, replace=False))
    return idx


def fit(
    spec: ModelSpec,
    params: dict[str, Any] | None,
    table: pd.DataFrame,
    features: list[str],
    seed: int,
    max_rows: int | None = None,
    eval_table: pd.DataFrame | None = None,
) -> tuple[Any, float]:
    idx = training_rows(table, max_rows, seed)
    X = table[features].to_numpy(dtype=np.float32)[idx]
    y = table["label"].to_numpy()[idx]
    groups = table["trip_id"].to_numpy()[idx]
    eval_set = None
    if eval_table is not None:
        m = eval_table["reliable"].to_numpy()
        eval_set = (
            eval_table.loc[m, features].to_numpy(dtype=np.float32),
            eval_table.loc[m, "label"].to_numpy(),
        )
    est = spec.make(seed, params)
    t0 = time.perf_counter()
    fit_model(spec, est, X, y, groups, eval_set)
    return est, time.perf_counter() - t0


def predict(est: Any, table: pd.DataFrame, features: list[str]) -> tuple[np.ndarray, float]:
    X = table[features].to_numpy(dtype=np.float32)
    t0 = time.perf_counter()
    p = est.predict_proba(X)[:, 1]
    return p, time.perf_counter() - t0


@dataclass
class CVResult:
    oof: np.ndarray
    fold_metrics: list[dict[str, float]]
    trip_stats: pd.DataFrame
    fit_seconds: list[float]
    history: list[dict[str, float]] | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    def mean(self, key: str) -> float:
        return float(np.mean([f[key] for f in self.fold_metrics]))

    def std(self, key: str) -> float:
        return float(np.std([f[key] for f in self.fold_metrics], ddof=1))


def cross_validate(
    spec: ModelSpec,
    params: dict[str, Any] | None,
    data: SplitData,
    features: list[str],
    folds: list[list[str]],
    seed: int,
    max_rows: int | None = None,
    record_history: bool = False,
) -> CVResult:
    table = data.table
    trips = table["trip_id"].to_numpy()
    oof = np.full(len(table), np.nan)
    fold_metrics, stats, fits = [], [], []
    history = None
    for k, val_trips in enumerate(folds):
        va = np.isin(trips, val_trips)
        tr_table, va_table = table.loc[~va], table.loc[va]
        want_hist = record_history and k == 0
        est, secs = fit(
            spec, params, tr_table, features, seed, max_rows, va_table if want_hist else None
        )
        if want_hist:
            history = iteration_history(spec, est)
        fits.append(secs)
        p, _ = predict(est, va_table, features)
        oof[va] = p
        st = per_trip_stats(va_table, p)
        stats.append(st.assign(fold=k))
        fold_metrics.append({"fold": k, **pooled(st)})
    return CVResult(oof, fold_metrics, pd.concat(stats, ignore_index=True), fits, history)
