"""Directed road network in projected metres, with bounded shortest paths."""

from __future__ import annotations

import heapq
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from waypoint.geo import Projector, bearing_deg
from waypoint.io import Trip


@dataclass
class RoadNetwork:
    """Arcs are straight directed segments between two nodes."""

    node_x: np.ndarray
    node_y: np.ndarray
    arc_from: np.ndarray
    arc_to: np.ndarray
    arc_len: np.ndarray = field(init=False)
    arc_bearing: np.ndarray = field(init=False)
    out_indptr: np.ndarray = field(init=False)
    out_arcs: np.ndarray = field(init=False)
    in_degree: np.ndarray = field(init=False)
    out_degree: np.ndarray = field(init=False)
    twin: np.ndarray = field(init=False)  # id of reverse arc, -1 if none

    def __post_init__(self) -> None:
        ax, ay = self.node_x[self.arc_from], self.node_y[self.arc_from]
        bx, by = self.node_x[self.arc_to], self.node_y[self.arc_to]
        self.arc_len = np.hypot(bx - ax, by - ay)
        self.arc_bearing = bearing_deg(bx - ax, by - ay)
        n = self.n_nodes
        order = np.argsort(self.arc_from, kind="stable")
        counts = np.bincount(self.arc_from, minlength=n)
        self.out_indptr = np.concatenate([[0], np.cumsum(counts)])
        self.out_arcs = order
        self.out_degree = counts
        self.in_degree = np.bincount(self.arc_to, minlength=n)
        self.twin = self._twins()
        # Plain Python lists make the heap-based Dijkstra several times faster.
        self._indptr_l = self.out_indptr.tolist()
        self._out_l = self.out_arcs.tolist()
        self._to_l = self.arc_to.tolist()
        self._len_l = self.arc_len.tolist()

    @classmethod
    def from_trip(cls, trip: Trip, projector: Projector) -> RoadNetwork:
        x, y = projector.forward(trip.node_lon, trip.node_lat)
        return cls(node_x=x, node_y=y, arc_from=trip.arc_from, arc_to=trip.arc_to)

    @property
    def n_nodes(self) -> int:
        return int(self.node_x.size)

    @property
    def n_arcs(self) -> int:
        return int(self.arc_from.size)

    def _twins(self) -> np.ndarray:
        n = np.int64(self.n_nodes)
        key = self.arc_from.astype(np.int64) * n + self.arc_to
        rev = self.arc_to.astype(np.int64) * n + self.arc_from
        order = np.argsort(key, kind="stable")
        pos = np.searchsorted(key[order], rev)
        pos = np.clip(pos, 0, key.size - 1)
        found = key[order][pos] == rev
        twin = np.where(found, order[pos], -1)
        twin[self.arc_from == self.arc_to] = -1
        return twin

    def components(self) -> dict[str, object]:
        """Weak and strong connectivity summary (nodes touched by arcs)."""
        n = self.n_nodes
        graph = coo_matrix(
            (np.ones(self.n_arcs), (self.arc_from, self.arc_to)), shape=(n, n)
        ).tocsr()
        n_weak, weak = connected_components(graph, directed=True, connection="weak")
        n_strong, strong = connected_components(graph, directed=True, connection="strong")
        isolated = int(((self.in_degree + self.out_degree) == 0).sum())
        weak_sizes = np.bincount(weak)
        strong_sizes = np.bincount(strong)
        return {
            "isolated_nodes": isolated,
            "weak_components": int(n_weak),
            "largest_weak_frac": float(weak_sizes.max() / n),
            "strong_components": int(n_strong),
            "largest_strong_frac": float(strong_sizes.max() / n),
            "strong_labels": strong,
        }


class ShortestPaths:
    """Bounded single-source Dijkstra over arc lengths, cached per source node.

    A cached search with bound B answers every later query with bound <= B.
    Node distances are exact within the bound and unknown (inf) beyond it.
    """

    def __init__(self, network: RoadNetwork, max_entries: int = 20000) -> None:
        self.net = network
        self.max_entries = max_entries
        self._cache: OrderedDict[int, tuple[float, dict[int, float], dict[int, int]]] = (
            OrderedDict()
        )
        self.hits = 0
        self.misses = 0

    def search(self, source: int, bound: float) -> tuple[dict[int, float], dict[int, int]]:
        entry = self._cache.get(source)
        if entry is not None and entry[0] >= bound:
            self._cache.move_to_end(source)
            self.hits += 1
            return entry[1], entry[2]
        self.misses += 1
        dist, pred = self._dijkstra(source, bound)
        self._cache[source] = (bound, dist, pred)
        if len(self._cache) > self.max_entries:
            self._cache.popitem(last=False)
        return dist, pred

    def _dijkstra(self, source: int, bound: float) -> tuple[dict[int, float], dict[int, int]]:
        indptr, out, to, length = (
            self.net._indptr_l,
            self.net._out_l,
            self.net._to_l,
            self.net._len_l,
        )
        dist: dict[int, float] = {source: 0.0}
        pred: dict[int, int] = {}
        done: set[int] = set()
        heap: list[tuple[float, int]] = [(0.0, source)]
        while heap:
            d, u = heapq.heappop(heap)
            if u in done:
                continue
            done.add(u)
            for k in range(indptr[u], indptr[u + 1]):
                arc = out[k]
                v = to[arc]
                nd = d + length[arc]
                if nd <= bound and nd < dist.get(v, np.inf):
                    dist[v] = nd
                    pred[v] = arc
                    heapq.heappush(heap, (nd, v))
        return dist, pred

    def distance(self, source: int, target: int, bound: float) -> float:
        dist, _ = self.search(source, bound)
        d = dist.get(target, np.inf)
        return d if d <= bound else np.inf

    def path_arcs(self, source: int, target: int, bound: float) -> list[int] | None:
        """Arcs of the shortest path source -> target, or None if beyond bound."""
        dist, pred = self.search(source, bound)
        if target not in dist or dist[target] > bound:
            return None
        arcs: list[int] = []
        node = target
        from_l = self.net.arc_from
        while node != source:
            arc = pred[node]
            arcs.append(arc)
            node = int(from_l[arc])
        arcs.reverse()
        return arcs
