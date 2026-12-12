"""Candidate arcs per GPS fix: arcs within R metres plus the K nearest arcs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from waypoint.geo import point_segment
from waypoint.network import RoadNetwork


@dataclass
class ArcHits:
    """Flat (observation, arc) pairs with exact geometry."""

    obs: np.ndarray
    arc: np.ndarray
    dist: np.ndarray
    t: np.ndarray

    def subset(self, mask: np.ndarray) -> ArcHits:
        return ArcHits(self.obs[mask], self.arc[mask], self.dist[mask], self.t[mask])

    @staticmethod
    def concat(parts: list[ArcHits]) -> ArcHits:
        return ArcHits(
            *(np.concatenate([getattr(p, f) for p in parts]) for f in ("obs", "arc", "dist", "t"))
        )


class CandidateIndex:
    """KD-tree over points sampled along every arc.

    Arcs are sampled every ``step`` metres, so a fix at exact distance d from
    an arc has a sample within d + step/2. A ball query of radius r + step/2
    followed by exact point-to-segment distance therefore finds every arc
    within r, with no false negatives.
    """

    def __init__(self, network: RoadNetwork, step: float) -> None:
        self.net = network
        self.step = float(step)
        n_samples = np.maximum(2, np.ceil(network.arc_len / self.step).astype(np.int64) + 1)
        arc_ids = np.repeat(np.arange(network.n_arcs), n_samples)
        starts = np.concatenate([[0], np.cumsum(n_samples)[:-1]])
        local = np.arange(arc_ids.size) - np.repeat(starts, n_samples)
        frac = local / np.repeat(n_samples - 1, n_samples)
        ax, ay = network.node_x[network.arc_from], network.node_y[network.arc_from]
        bx, by = network.node_x[network.arc_to], network.node_y[network.arc_to]
        sx = ax[arc_ids] + frac * (bx - ax)[arc_ids]
        sy = ay[arc_ids] + frac * (by - ay)[arc_ids]
        self.sample_arc = arc_ids
        self.tree = cKDTree(np.column_stack([sx, sy]))

    def arcs_within(
        self, px: np.ndarray, py: np.ndarray, radius: float, obs_ids: np.ndarray | None = None
    ) -> ArcHits:
        """Every (fix, arc) pair with exact distance <= radius."""
        if obs_ids is None:
            obs_ids = np.arange(px.size)
        if px.size == 0:
            empty = np.array([], dtype=np.int64)
            return ArcHits(empty, empty, np.array([]), np.array([]))
        hits = self.tree.query_ball_point(np.column_stack([px, py]), r=radius + self.step / 2.0)
        lens = np.fromiter((len(h) for h in hits), dtype=np.int64, count=len(hits))
        if lens.sum() == 0:
            empty = np.array([], dtype=np.int64)
            return ArcHits(empty, empty, np.array([]), np.array([]))
        local = np.repeat(np.arange(px.size), lens)
        samples = np.concatenate([np.asarray(h, dtype=np.int64) for h in hits if h])
        arcs = self.sample_arc[samples]
        key = np.unique(local.astype(np.int64) * self.net.n_arcs + arcs)
        local, arcs = key // self.net.n_arcs, key % self.net.n_arcs
        net = self.net
        dist, t, _ = point_segment(
            px[local],
            py[local],
            net.node_x[net.arc_from[arcs]],
            net.node_y[net.arc_from[arcs]],
            net.node_x[net.arc_to[arcs]],
            net.node_y[net.arc_to[arcs]],
        )
        keep = dist <= radius
        return ArcHits(obs_ids[local[keep]], arcs[keep], dist[keep], t[keep])

    def nearby(
        self, px: np.ndarray, py: np.ndarray, radius: float, k: int, fallback: float
    ) -> ArcHits:
        """All arcs within ``radius`` for every fix, widened to ``fallback`` for
        fixes with fewer than ``k`` arcs inside ``radius``."""
        obs_ids = np.arange(px.size)
        first = self.arcs_within(px, py, radius, obs_ids)
        counts = np.bincount(first.obs, minlength=px.size)
        short = np.flatnonzero(counts < k)
        if short.size == 0 or fallback <= radius:
            return first
        wide = self.arcs_within(px[short], py[short], fallback, short)
        keep_first = counts[first.obs] >= k
        return ArcHits.concat([first.subset(keep_first), wide])


def select_candidates(hits: ArcHits, radius: float, k: int) -> pd.DataFrame:
    """Candidate set per fix: arcs within ``radius`` plus the ``k`` nearest.

    Ties are broken by arc id so the result is deterministic. Returns columns
    obs, arc, dist, t, order (0 = nearest), sorted by (obs, dist, arc).
    """
    df = pd.DataFrame({"obs": hits.obs, "arc": hits.arc, "dist": hits.dist, "t": hits.t})
    df = df.sort_values(["obs", "dist", "arc"], kind="stable").reset_index(drop=True)
    df["order"] = df.groupby("obs").cumcount()
    keep = (df["dist"] <= radius) | (df["order"] < k)
    return df.loc[keep].reset_index(drop=True)


def generate_candidates(
    index: CandidateIndex, px: np.ndarray, py: np.ndarray, radius: float, k: int, fallback: float
) -> pd.DataFrame:
    search = max(radius, 2.0 * index.step)
    hits = index.nearby(px, py, search, k, fallback)
    return select_candidates(hits, radius, k)
