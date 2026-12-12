"""Candidate generation and feature table."""

from __future__ import annotations

import numpy as np
import pytest

from waypoint.candidates import generate_candidates, select_candidates
from waypoint.context import TripContext
from waypoint.features import ALL_FEATURES, FEATURE_GROUPS, features_for_groups
from waypoint.geo import point_segment
from waypoint.inference import candidate_table


@pytest.fixture
def ctx(cfg) -> TripContext:
    return TripContext.load(cfg.train_dir, "00000001", cfg)


def brute_force(ctx: TripContext, radius: float):
    net = ctx.network
    d, _, _ = point_segment(
        ctx.x[:, None],
        ctx.y[:, None],
        net.node_x[net.arc_from][None],
        net.node_y[net.arc_from][None],
        net.node_x[net.arc_to][None],
        net.node_y[net.arc_to][None],
    )
    return d


@pytest.mark.parametrize("radius", [5.0, 20.0, 45.0])
def test_index_has_no_false_negatives(ctx: TripContext, radius: float) -> None:
    d = brute_force(ctx, radius)
    hits = ctx.index.arcs_within(ctx.x, ctx.y, radius)
    got = set(zip(hits.obs.tolist(), hits.arc.tolist(), strict=True))
    want = set(zip(*np.nonzero(d <= radius), strict=True))
    assert got == {(int(a), int(b)) for a, b in want}
    assert np.allclose(hits.dist, d[hits.obs, hits.arc])


def test_radius_plus_k_rule(ctx: TripContext) -> None:
    c = generate_candidates(ctx.index, ctx.x, ctx.y, radius=10.0, k=4, fallback=250.0)
    d = brute_force(ctx, 250.0)
    for obs, g in c.groupby("obs"):
        nearest4 = set(np.lexsort((np.arange(d.shape[1]), d[obs]))[:4])
        within = set(np.flatnonzero(d[obs] <= 10.0))
        assert set(g["arc"]) == nearest4 | within
    assert c.groupby("obs")["dist"].apply(lambda s: s.is_monotonic_increasing).all()


def test_select_candidates_breaks_ties_by_arc_id() -> None:
    from waypoint.candidates import ArcHits

    hits = ArcHits(np.array([0, 0, 0]), np.array([7, 3, 5]), np.array([2.0, 2.0, 9.0]), np.zeros(3))
    c = select_candidates(hits, radius=1.0, k=1)
    assert c["arc"].tolist() == [3]


def test_empty_candidates_when_nothing_is_near(ctx: TripContext) -> None:
    far_x, far_y = np.array([ctx.x[0] + 5000.0]), np.array([ctx.y[0] + 5000.0])
    c = generate_candidates(ctx.index, far_x, far_y, radius=30.0, k=8, fallback=250.0)
    assert len(c) == 0


def test_feature_table_shape_order_and_values(ctx: TripContext, cfg) -> None:
    table = candidate_table(ctx, cfg)
    assert list(table.columns[:5]) == ["obs", "arc", "dist", "t", "order"]
    feats = table[ALL_FEATURES]
    assert feats.shape[1] == sum(len(v) for v in FEATURE_GROUPS.values())
    assert np.isfinite(feats.to_numpy()).all()
    assert (feats["bearing_diff_deg"].between(0, 180)).all()
    assert (feats["offset_frac"].between(0, 1)).all()
    assert (feats["dist_rank"] >= 0).all() and (feats["dist_gap_m"] >= -1e-9).all()
    # driving along the true arc, the correct direction has positive along-arc speed
    true_dir = feats.loc[(table["dist"] < 8) & (feats["bearing_diff_deg"] < 30), "along_speed_mps"]
    assert (true_dir > 0).mean() > 0.9


def test_features_for_groups() -> None:
    assert features_for_groups(["motion"]) == FEATURE_GROUPS["motion"]
    with pytest.raises(ValueError):
        features_for_groups(["nope"])
