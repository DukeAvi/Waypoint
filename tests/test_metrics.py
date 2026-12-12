"""Metric definitions."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score, log_loss

from waypoint.metrics import (
    bootstrap_ci,
    candidate_counts,
    continuity,
    counts_metrics,
    dedupe,
    edit_distance,
    per_trip_stats,
    pooled,
    route_metrics,
    top1_per_fix,
)
from waypoint.network import RoadNetwork, ShortestPaths


def test_counts_match_sklearn() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = np.clip(rng.random(500) * 0.6 + y * 0.3, 0, 1)
    c = candidate_counts(y, p)
    m = counts_metrics(c.tn, c.fp, c.fn, c.tp, c.logloss_sum, c.rows)
    assert m["macro_f1"] == pytest.approx(f1_score(y, p >= 0.5, average="macro"))
    assert m["log_loss"] == pytest.approx(log_loss(y, p))


def _lev(a, b):
    d = np.arange(len(b) + 1)
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, yv in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != yv))
    return int(d[-1])


def test_edit_distance_matches_reference_implementation() -> None:
    rng = np.random.default_rng(1)
    for _ in range(200):
        a = rng.integers(0, 4, rng.integers(0, 8)).tolist()
        b = rng.integers(0, 4, rng.integers(0, 8)).tolist()
        assert edit_distance(a, b) == _lev(a, b)


def test_route_metrics_and_dedupe() -> None:
    assert dedupe([3, 3, -1, 3, 4, 4]) == [3, 4]
    m = route_metrics([1, 1, 2, 3], np.array([1, 2, 3]))
    assert m["route_f1"] == 1.0 and m["route_edit_similarity"] == 1.0
    m = route_metrics([1, 9, 3], np.array([1, 2, 3]))
    assert m["route_precision"] == pytest.approx(2 / 3) and m[
        "route_edit_similarity"
    ] == pytest.approx(2 / 3)


def test_top1_counts_ties_and_misses() -> None:
    table = pd.DataFrame({"trip_id": ["a"] * 5, "obs": [0, 0, 1, 1, 2], "label": [1, 0, 0, 0, 0]})
    out = top1_per_fix(table, np.array([0.9, 0.1, 0.6, 0.4, 0.9]))
    assert out["correct"].tolist() == [True, False, False]  # fix 2's reference is not a candidate


def test_pooled_and_bootstrap() -> None:
    table = pd.DataFrame(
        {
            "trip_id": list("aabbcc"),
            "obs": [0, 0, 0, 0, 0, 0],
            "label": [1, 0, 1, 0, 0, 1],
            "reliable": [True] * 6,
        }
    )
    stats = per_trip_stats(table, np.array([0.9, 0.2, 0.8, 0.1, 0.7, 0.3]))
    m = pooled(stats)
    assert m["top1"] == pytest.approx(2 / 3)
    ci = bootstrap_ci(stats, 500, 0)
    assert ci["top1"][0] <= m["top1"] <= ci["top1"][1]


def test_continuity_rules() -> None:
    # 0 -> 1 -> 2 with reverse arcs, plus an unconnected arc far away
    net = RoadNetwork(
        np.array([0.0, 100, 200, 5000, 5100]),
        np.zeros(5),
        np.array([0, 1, 1, 2, 3]),
        np.array([1, 2, 0, 1, 4]),
    )
    sp = ShortestPaths(net)
    t = np.arange(6, dtype=float)
    arcs = np.array([0, 0, 1, 4, -1, 1])
    c, pairs = continuity(arcs, t, net, sp, 40.0, 25.0)
    # pairs: 0-0 ok, 0-1 ok, 1-4 broken, 4-(-1) broken, (-1)-1 broken
    assert pairs == 5 and c == pytest.approx(2 / 5)
    flip, _ = continuity(np.array([0, 2]), t[:2], net, sp, 40.0, 25.0)  # 0->1 then 1->0: twin flip
    assert flip == 0.0
    assert list(itertools.islice(iter(arcs), 1)) == [0]
