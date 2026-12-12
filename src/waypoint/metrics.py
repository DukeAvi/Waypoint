"""Metrics for candidates, fixes and routes.

Definitions (also in docs/METHODOLOGY.md):

* Candidate level: binary label "this candidate is the reference arc", one
  row per (fix, candidate). Macro F1 is the unweighted mean of the F1 of both
  classes at threshold 0.5. Precision and recall refer to the positive class.
* Top-1 accuracy: share of scored fixes whose highest-probability candidate
  is the reference arc. A scored fix has a reliable reference label.
* Candidate miss rate: share of fixes whose reference arc is not among the
  candidates.
* Route continuity: share of adjacent fix pairs whose predicted arcs are
  equal or joined by a directed network path no longer than
  max_speed * dt + slack. A pair with an unmatched fix counts as broken, and
  so does a flip onto the reverse arc of the same street (twin), which in
  predictions is almost always a direction error rather than a U-turn.
* Route (sequence) metrics compare the set and order of predicted arcs with
  the reference route arcs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from waypoint.network import RoadNetwork, ShortestPaths

EPS = 1e-15


@dataclass
class CandidateCounts:
    tn: int
    fp: int
    fn: int
    tp: int
    logloss_sum: float
    rows: int


def candidate_counts(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> CandidateCounts:
    y = np.asarray(y).astype(bool)
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    pred = p >= threshold
    ll = -(np.log(p[y]).sum() + np.log(1 - p[~y]).sum())
    return CandidateCounts(
        tn=int((~pred & ~y).sum()),
        fp=int((pred & ~y).sum()),
        fn=int((~pred & y).sum()),
        tp=int((pred & y).sum()),
        logloss_sum=float(ll),
        rows=int(y.size),
    )


def f1(tp: float, fp: float, fn: float) -> float:
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom else 0.0


def counts_metrics(
    tn: float, fp: float, fn: float, tp: float, logloss_sum: float, rows: float
) -> dict[str, float]:
    return {
        "macro_f1": (f1(tp, fp, fn) + f1(tn, fn, fp)) / 2,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "accuracy": (tp + tn) / rows if rows else 0.0,
        "log_loss": logloss_sum / rows if rows else float("nan"),
    }


def top1_per_fix(table: pd.DataFrame, prob: np.ndarray) -> pd.DataFrame:
    """Per fix: whether the argmax candidate is labelled positive.

    ``table`` needs trip_id, obs, label. Returns trip_id, obs, correct.
    """
    df = pd.DataFrame(
        {
            "trip_id": table["trip_id"].to_numpy(),
            "obs": table["obs"].to_numpy(),
            "p": prob,
            "label": table["label"].to_numpy(),
        }
    )
    df = df.sort_values(["trip_id", "obs", "p"], ascending=[True, True, False], kind="stable")
    first = df.drop_duplicates(["trip_id", "obs"], keep="first")
    return pd.DataFrame(
        {
            "trip_id": first["trip_id"].to_numpy(),
            "obs": first["obs"].to_numpy(),
            "correct": first["label"].to_numpy() == 1,
        }
    )


def per_trip_stats(table: pd.DataFrame, prob: np.ndarray) -> pd.DataFrame:
    """Sufficient statistics per trip, on reliable rows, for pooled metrics and bootstrap."""
    mask = table["reliable"].to_numpy()
    t = table.loc[mask]
    p = np.asarray(prob)[mask]
    rows = []
    top = top1_per_fix(t, p)
    top_by_trip = top.groupby("trip_id")["correct"].agg(["sum", "count"])
    for trip_id, idx in t.groupby("trip_id").indices.items():
        c = candidate_counts(t["label"].to_numpy()[idx], p[idx])
        rows.append(
            {
                "trip_id": trip_id,
                "tn": c.tn,
                "fp": c.fp,
                "fn": c.fn,
                "tp": c.tp,
                "logloss_sum": c.logloss_sum,
                "rows": c.rows,
                "top1_correct": int(top_by_trip.loc[trip_id, "sum"]),
                "fixes": int(top_by_trip.loc[trip_id, "count"]),
            }
        )
    return pd.DataFrame(rows)


SUM_COLS = ["tn", "fp", "fn", "tp", "logloss_sum", "rows", "top1_correct", "fixes"]


def pooled(stats: pd.DataFrame) -> dict[str, float]:
    s = stats[SUM_COLS].sum()
    out = counts_metrics(s.tn, s.fp, s.fn, s.tp, s.logloss_sum, s.rows)
    out["top1"] = s.top1_correct / s.fixes if s.fixes else float("nan")
    return out


def bootstrap_ci(
    stats: pd.DataFrame, n_resamples: int, seed: int, alpha: float = 0.05
) -> dict[str, tuple[float, float]]:
    """Percentile intervals from resampling whole trips with replacement."""
    rng = np.random.default_rng(seed)
    arr = stats[SUM_COLS].to_numpy(dtype=np.float64)
    n = arr.shape[0]
    draws = rng.integers(0, n, size=(n_resamples, n))
    sums = arr[draws].sum(axis=1)  # (resamples, cols)
    values: dict[str, list[float]] = {}
    for row in sums:
        m = counts_metrics(*row[:6])
        m["top1"] = row[6] / row[7] if row[7] else np.nan
        for k, v in m.items():
            values.setdefault(k, []).append(v)
    return {
        k: (float(np.nanquantile(v, alpha / 2)), float(np.nanquantile(v, 1 - alpha / 2)))
        for k, v in values.items()
    }


def paired_bootstrap_diff(
    a: pd.Series, b: pd.Series, weights: pd.Series, n_resamples: int, seed: int
) -> tuple[float, float, float]:
    """Difference of weighted means (a - b) over trips, with a trip-bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    a, b, w = a.to_numpy(float), b.to_numpy(float), weights.to_numpy(float)
    point = float(np.sum((a - b) * w) / np.sum(w))
    draws = rng.integers(0, a.size, size=(n_resamples, a.size))
    diffs = ((a - b)[draws] * w[draws]).sum(1) / w[draws].sum(1)
    return point, float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))


# route level


def continuity(
    arcs: np.ndarray,
    t: np.ndarray,
    net: RoadNetwork,
    paths: ShortestPaths,
    max_speed_mps: float,
    slack_m: float,
) -> tuple[float, int]:
    """Share of adjacent fix pairs whose predicted arcs are connected."""
    n = arcs.size
    if n < 2:
        return float("nan"), 0
    ok = 0
    for i in range(n - 1):
        a, b = int(arcs[i]), int(arcs[i + 1])
        if a < 0 or b < 0:
            continue
        if a == b:
            ok += 1
            continue
        if net.twin[a] == b:
            continue
        limit = max_speed_mps * float(t[i + 1] - t[i]) + slack_m
        if paths.distance(int(net.arc_to[a]), int(net.arc_from[b]), limit) <= limit:
            ok += 1
    return ok / (n - 1), n - 1


def dedupe(seq: np.ndarray | list[int]) -> list[int]:
    out: list[int] = []
    for a in seq:
        a = int(a)
        if a >= 0 and (not out or out[-1] != a):
            out.append(a)
    return out


def edit_distance(a: list[int], b: list[int]) -> int:
    """Levenshtein distance between two integer sequences (O(len(a) * len(b)))."""
    if not a:
        return len(b)
    if not b:
        return len(a)
    bb = np.asarray(b)
    prev = np.arange(len(b) + 1)
    for i, x in enumerate(a, start=1):
        sub = prev[:-1] + (bb != x)
        cur = np.empty_like(prev)
        cur[0] = i
        cur[1:] = np.minimum(prev[1:] + 1, sub)
        # insertion needs a running minimum along the row
        cur = np.minimum(
            cur, np.minimum.accumulate(cur - np.arange(cur.size)) + np.arange(cur.size)
        )
        prev = cur
    return int(prev[-1])


def route_metrics(pred_arcs: list[int], ref_route: np.ndarray) -> dict[str, float]:
    """Arc-set precision/recall/F1 and normalised edit similarity vs the reference route."""
    pred = dedupe(pred_arcs)
    ref = dedupe(ref_route)
    ps, rs = set(pred), set(ref)
    inter = len(ps & rs)
    prec = inter / len(ps) if ps else 0.0
    rec = inter / len(rs) if rs else 0.0
    f = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    ed = edit_distance(pred, ref)
    sim = 1 - ed / max(len(pred), len(ref), 1)
    return {
        "route_precision": prec,
        "route_recall": rec,
        "route_f1": f,
        "route_edit_similarity": sim,
    }
