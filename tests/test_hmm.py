"""Viterbi on toy graphs, and each explicit edge case of the decoder."""

from __future__ import annotations

import numpy as np
import pytest

from waypoint.config import HMMConfig
from waypoint.hmm import (
    EVENT_CONTINUE,
    EVENT_DISCONNECTED,
    EVENT_GAP_RESET,
    EVENT_START,
    EVENT_UNMATCHED,
    Lattice,
    Step,
    build_lattice,
    viterbi,
)
from waypoint.network import RoadNetwork, ShortestPaths


def line_network() -> RoadNetwork:
    """0 -> 1 -> 2 -> 3 along x (100 m arcs) plus a disconnected arc 4 -> 5 beside it."""
    x = np.array([0.0, 100.0, 200.0, 300.0, 0.0, 300.0])
    y = np.array([0.0, 0.0, 0.0, 0.0, 15.0, 15.0])
    return RoadNetwork(x, y, np.array([0, 1, 2, 4]), np.array([1, 2, 3, 5]))


def make_lattice(
    net: RoadNetwork, steps: list[Step], times: list[float], xs: list[float], cfg: HMMConfig
) -> Lattice:
    from waypoint.hmm import route_bound, route_distances

    paths = ShortestPaths(net)
    obs = [s.obs for s in steps]
    t = np.asarray(times)[obs]
    x = np.asarray(xs)[obs]
    gps = np.abs(np.diff(x))
    dt = np.diff(t)
    bound = route_bound(gps, cfg)
    route = [
        route_distances(
            net, paths, steps[i], steps[i + 1], float(bound[i]), cfg.backtrack_tolerance_m
        )
        for i in range(len(steps) - 1)
    ]
    return Lattice(len(times), steps, route, gps, dt, net, paths, bound)


def step(obs: int, arcs: list[int], fracs: list[float], probs: list[float]) -> Step:
    return Step(obs, np.array(arcs), np.array(fracs), np.zeros(len(arcs)), np.array(probs))


CFG = HMMConfig(beta_m=5.0, disconnected_log_penalty=-25.0, gap_reset_s=60.0)


def test_transitions_override_a_single_noisy_emission() -> None:
    net = line_network()
    xs = [20.0, 50.0, 80.0, 110.0, 140.0]
    # fix 2 prefers the disconnected parallel arc 3 (4->5), but everything around it is on arcs 0/1
    steps = [
        step(0, [0, 3], [0.2, 0.07], [0.9, 0.1]),
        step(1, [0, 3], [0.5, 0.17], [0.9, 0.1]),
        step(2, [0, 3], [0.8, 0.27], [0.4, 0.6]),
        step(3, [1, 3], [0.1, 0.37], [0.9, 0.1]),
        step(4, [1, 3], [0.4, 0.47], [0.9, 0.1]),
    ]
    lat = make_lattice(net, steps, [0, 3, 6, 9, 12], xs, CFG)
    res = viterbi(lat, CFG)
    assert res.arcs.tolist() == [0, 0, 0, 1, 1]
    assert res.events[0] == EVENT_START and set(res.events[1:]) == {EVENT_CONTINUE}
    assert res.route_segments == [[0, 1]]


def test_route_distance_same_arc_and_next_arc() -> None:
    from waypoint.hmm import route_distances

    net = line_network()
    paths = ShortestPaths(net)
    a = step(0, [0], [0.5], [1.0])
    b = step(1, [0, 1, 2], [0.8, 0.3, 0.0], [1, 1, 1])
    d = route_distances(net, paths, a, b, bound=500.0, backtrack_tol=10.0)
    assert d[0].tolist() == pytest.approx([30.0, 80.0, 150.0])
    back = step(1, [0], [0.45], [1.0])  # 5 m backwards: jitter, counts as 0
    assert route_distances(net, paths, a, back, 500.0, 10.0)[0, 0] == 0.0
    far_back = step(1, [0], [0.1], [1.0])  # 40 m backwards and no loop: impossible
    assert np.isinf(route_distances(net, paths, a, far_back, 500.0, 10.0)[0, 0])


def test_empty_candidate_set_is_unmatched_and_bridged() -> None:
    net = line_network()
    steps = [step(0, [0], [0.2], [0.9]), step(2, [0], [0.6], [0.9]), step(3, [1], [0.1], [0.9])]
    lat = make_lattice(net, steps, [0, 1, 2, 3], [20.0, 40.0, 60.0, 110.0], CFG)
    res = viterbi(lat, CFG)
    assert res.arcs.tolist() == [0, -1, 0, 1]
    assert res.events[1] == EVENT_UNMATCHED
    assert res.events[2] == EVENT_CONTINUE  # the chain continued across the unmatched fix


def test_no_candidates_at_all() -> None:
    net = line_network()
    lat = Lattice(3, [], [], np.zeros(0), np.zeros(0), net, ShortestPaths(net), np.zeros(0))
    res = viterbi(lat, CFG)
    assert res.arcs.tolist() == [-1, -1, -1] and set(res.events) == {EVENT_UNMATCHED}


def test_gap_resets_chain_and_route() -> None:
    net = line_network()
    # 5 minutes between fix 1 and 2: the next segment is decided by its own evidence
    steps = [
        step(0, [0], [0.2], [0.9]),
        step(1, [0], [0.4], [0.9]),
        step(2, [2, 3], [0.5, 0.5], [0.8, 0.2]),
        step(3, [2, 3], [0.7, 0.7], [0.8, 0.2]),
    ]
    lat = make_lattice(net, steps, [0, 1, 301, 302], [20.0, 40.0, 250.0, 270.0], CFG)
    res = viterbi(lat, CFG)
    assert res.arcs.tolist() == [0, 0, 2, 2]
    assert res.events[2] == EVENT_GAP_RESET
    assert res.route_segments == [[0], [2]]  # no road invented across the gap


def test_disconnected_jump_is_penalised_not_impossible() -> None:
    net = line_network()
    # The only candidates of the last two fixes are on the disconnected arc 3
    steps = [
        step(0, [0], [0.2], [0.9]),
        step(1, [0], [0.4], [0.9]),
        step(2, [3], [0.5], [0.9]),
        step(3, [3], [0.6], [0.9]),
    ]
    lat = make_lattice(net, steps, [0, 1, 2, 3], [20.0, 40.0, 150.0, 180.0], CFG)
    res = viterbi(lat, CFG)
    assert res.arcs.tolist() == [0, 0, 3, 3]
    assert res.events[2] == EVENT_DISCONNECTED
    assert np.isfinite(res.log_score)
    assert res.route_segments == [[0], [3]]


def test_build_lattice_on_real_trip_matches_truth(cfg) -> None:
    from waypoint.context import TripContext
    from waypoint.inference import candidate_table

    from .conftest import write_trip

    truth = write_trip(cfg.train_dir, "00000001")
    ctx = TripContext.load(cfg.train_dir, "00000001", cfg)
    table = candidate_table(ctx, cfg)
    # emissions from a deliberately weak scorer: closer is better, no direction information
    prob = np.exp(-table["dist"].to_numpy() / 10.0) * 0.5
    res = viterbi(build_lattice(ctx, table, prob, cfg.hmm), cfg.hmm)
    clf = table.loc[table.groupby("obs")["dist"].idxmin(), "arc"].to_numpy()
    assert (res.arcs == truth).mean() > (clf == truth).mean()
    assert (res.arcs == truth).mean() > 0.9  # transitions recover the direction of travel
