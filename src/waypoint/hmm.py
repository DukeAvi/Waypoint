"""HMM over candidate arcs with Viterbi decoding, in log space.

Hidden state at fix i: one of the candidate arcs of fix i.

Emission  log e_i(c) = w_e * log max(p_clf(c), p_min) - w_d * 0.5 * (d_ic / sigma)^2

Transition between candidate u at fix i and v at the next fix j with
candidates, after Newson and Krumm (2009):

    log a(u, v) = -| route(u, v) - |x_j - x_i| | / beta

route(u, v) is the directed network distance from u's projection point to
v's projection point: the rest of arc u, the shortest node path from u's end
to v's start, then the first part of v. Moving forward on the same arc is
the plain along-arc distance; small backward moves (GPS jitter) count as 0.

Edge cases (all covered in tests/test_hmm.py):

* empty candidate set: the fix gets no state and is reported unmatched
  (arc -1). The chain bridges from the previous fix with candidates to the
  next one, using their real time and displacement.
* GPS gap: if the time between consecutive states exceeds ``gap_reset_s``
  the chain restarts. The transition is uniform, so the new segment is
  decided by its own evidence and no path is invented across the gap.
* no feasible path (route longer than the bound, or no path at all): the
  transition gets a finite ``disconnected_log_penalty`` instead of -inf, so a
  break in the network never makes the whole sequence impossible. Such steps
  are reported as ``disconnected``.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from waypoint.config import HMMConfig
from waypoint.context import TripContext
from waypoint.network import RoadNetwork, ShortestPaths

EVENT_START = "start"
EVENT_CONTINUE = "continue"
EVENT_GAP_RESET = "gap_reset"
EVENT_DISCONNECTED = "disconnected"
EVENT_UNMATCHED = "unmatched"


@dataclass
class Step:
    obs: int
    arc: np.ndarray
    frac: np.ndarray
    dist: np.ndarray
    prob: np.ndarray


@dataclass
class Lattice:
    n_obs: int
    steps: list[Step]
    route: list[
        np.ndarray
    ]  # route[s]: (len(steps[s]), len(steps[s+1])) metres, inf = no path in bound
    gps_disp: np.ndarray  # per transition s -> s+1
    dt: np.ndarray  # per transition
    network: RoadNetwork | None
    paths: ShortestPaths | None
    route_bound: np.ndarray  # bound used when the lattice was built

    def detached(self) -> Lattice:
        """Copy without the network, small enough to send between processes.

        Viterbi works on a detached lattice; route reconstruction does not.
        """
        return Lattice(
            self.n_obs, self.steps, self.route, self.gps_disp, self.dt, None, None, self.route_bound
        )


@dataclass
class DecodeResult:
    arcs: np.ndarray
    events: list[str]
    route_segments: list[list[int]] = field(default_factory=list)
    log_score: float = float("nan")

    def counts(self) -> dict[str, int]:
        values, counts = np.unique(np.asarray(self.events), return_counts=True)
        return {str(v): int(c) for v, c in zip(values, counts, strict=True)}


def route_bound(gps_disp: np.ndarray | float, cfg: HMMConfig) -> np.ndarray:
    return np.minimum(
        cfg.max_route_m, cfg.max_route_factor * np.asarray(gps_disp) + cfg.route_slack_m
    )


def route_distances(
    net: RoadNetwork,
    paths: ShortestPaths,
    a: Step,
    b: Step,
    bound: float,
    backtrack_tol: float,
) -> np.ndarray:
    """Directed network distance between every pair of candidates of two fixes."""
    out = np.full((a.arc.size, b.arc.size), np.inf)
    len_a = net.arc_len[a.arc]
    len_b = net.arc_len[b.arc]
    tail = (1.0 - a.frac) * len_a  # rest of arc u
    head = b.frac * len_b  # start of arc v up to the projection
    to_nodes = net.arc_to[a.arc]
    from_nodes = net.arc_from[b.arc].tolist()
    for i in range(a.arc.size):
        budget = bound - tail[i]
        if budget >= 0:
            dist, _ = paths.search(int(to_nodes[i]), budget)
            for j, node in enumerate(from_nodes):
                d = dist.get(node)
                if d is not None:
                    out[i, j] = tail[i] + d + head[j]
        same = b.arc == a.arc[i]
        if same.any():
            along = (b.frac[same] - a.frac[i]) * len_a[i]
            forward = along >= -backtrack_tol
            vals = out[i, same]
            vals[forward] = np.maximum(along[forward], 0.0)
            out[i, same] = vals
    out[out > bound] = np.inf
    return out


def build_lattice(
    ctx: TripContext, table: pd.DataFrame, prob: np.ndarray, cfg: HMMConfig
) -> Lattice:
    """Group candidates by fix and precompute every transition's route distance."""
    obs = table["obs"].to_numpy()
    order = np.argsort(obs, kind="stable")
    obs_sorted = obs[order]
    bounds = np.flatnonzero(np.r_[True, obs_sorted[1:] != obs_sorted[:-1], True])
    arc = table["arc"].to_numpy()[order]
    frac = table["t"].to_numpy()[order]
    dist = table["dist"].to_numpy()[order]
    p = np.asarray(prob)[order]
    steps = (
        [
            Step(int(obs_sorted[s]), arc[s:e], frac[s:e], dist[s:e], p[s:e])
            for s, e in itertools.pairwise(bounds)
        ]
        if obs.size
        else []
    )

    idx = np.array([s.obs for s in steps], dtype=np.int64)
    if idx.size > 1:
        gps = np.hypot(np.diff(ctx.x[idx]), np.diff(ctx.y[idx]))
        dt = np.diff(ctx.t[idx])
    else:
        gps, dt = np.zeros(0), np.zeros(0)
    bound = route_bound(gps, cfg)
    route = []
    for s in range(len(steps) - 1):
        if dt[s] > cfg.gap_reset_s:
            route.append(np.full((steps[s].arc.size, steps[s + 1].arc.size), np.inf))
            continue
        route.append(
            route_distances(
                ctx.network,
                ctx.paths,
                steps[s],
                steps[s + 1],
                float(bound[s]),
                cfg.backtrack_tolerance_m,
            )
        )
    return Lattice(ctx.trip.n_obs, steps, route, gps, dt, ctx.network, ctx.paths, bound)


def emission_logp(step: Step, cfg: HMMConfig) -> np.ndarray:
    logp = cfg.emission_weight * np.log(np.maximum(step.prob, cfg.min_prob))
    if cfg.distance_weight:
        logp = logp - cfg.distance_weight * 0.5 * (step.dist / cfg.sigma_m) ** 2
    return logp


def transition_logp(route: np.ndarray, gps_disp: float, bound: float, cfg: HMMConfig) -> np.ndarray:
    feasible = route <= bound
    logp = np.full(route.shape, cfg.disconnected_log_penalty)
    logp[feasible] = -np.abs(route[feasible] - gps_disp) / cfg.beta_m
    return logp


def viterbi(lattice: Lattice, cfg: HMMConfig, reconstruct: bool = True) -> DecodeResult:
    n = lattice.n_obs
    arcs = np.full(n, -1, dtype=np.int64)
    events = [EVENT_UNMATCHED] * n
    steps = lattice.steps
    if not steps:
        return DecodeResult(arcs, events, [], float("-inf"))

    bound = route_bound(lattice.gps_disp, cfg)
    score = emission_logp(steps[0], cfg)
    back: list[np.ndarray] = []
    kinds: list[str] = []
    for s in range(1, len(steps)):
        emit = emission_logp(steps[s], cfg)
        if lattice.dt[s - 1] > cfg.gap_reset_s:
            best = int(np.argmax(score))
            back.append(np.full(steps[s].arc.size, best))
            score = score[best] + emit
            kinds.append(EVENT_GAP_RESET)
            continue
        trans = transition_logp(lattice.route[s - 1], lattice.gps_disp[s - 1], bound[s - 1], cfg)
        total = score[:, None] + trans
        prev = np.argmax(total, axis=0)
        back.append(prev)
        score = total[prev, np.arange(prev.size)] + emit
        kinds.append(EVENT_CONTINUE)

    state = np.empty(len(steps), dtype=np.int64)
    state[-1] = int(np.argmax(score))
    for s in range(len(steps) - 1, 0, -1):
        state[s - 1] = back[s - 1][state[s]]

    for s, step in enumerate(steps):
        arcs[step.obs] = int(step.arc[state[s]])
        if s == 0:
            events[step.obs] = EVENT_START
        elif kinds[s - 1] == EVENT_GAP_RESET:
            events[step.obs] = EVENT_GAP_RESET
        elif not lattice.route[s - 1][state[s - 1], state[s]] <= bound[s - 1]:
            events[step.obs] = EVENT_DISCONNECTED
        else:
            events[step.obs] = EVENT_CONTINUE

    result = DecodeResult(arcs, events, [], float(score.max()))
    if reconstruct and lattice.paths is not None:
        result.route_segments = reconstruct_route(lattice, state, events, bound)
    return result


def reconstruct_route(
    lattice: Lattice, state: np.ndarray, events: list[str], bound: np.ndarray
) -> list[list[int]]:
    """Connected arc sequences: decoded arcs plus the shortest path between them.

    A new segment starts after a gap reset or a disconnected step, so no
    road is invented where the decoder found no feasible path.
    """
    net, steps = lattice.network, lattice.steps
    assert net is not None and lattice.paths is not None
    segments: list[list[int]] = []
    current: list[int] = []
    prev_arc = -1
    for s, step in enumerate(steps):
        a = int(step.arc[state[s]])
        ev = events[step.obs]
        if s == 0 or ev in (EVENT_GAP_RESET, EVENT_DISCONNECTED):
            if current:
                segments.append(current)
            current = [a]
        elif a != prev_arc:
            # Fill the network path between the two decoded arcs.
            budget = float(bound[s - 1])
            gap = lattice.paths.path_arcs(int(net.arc_to[prev_arc]), int(net.arc_from[a]), budget)
            if gap is None:
                segments.append(current)
                current = [a]
            else:
                current.extend(gap)
                current.append(a)
        prev_arc = a
    if current:
        segments.append(current)
    return segments
