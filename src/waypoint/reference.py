"""Reference routes: loading and per-observation alignment.

Used only offline (labels, evaluation) and by the server-side scorer. The
inference path in :mod:`waypoint.inference` does not import this module.

``.route`` lists the arcs travelled, in order, but has far fewer rows than the
track. Each fix i gets a route position j(i), non-decreasing in time, that
minimises the summed perpendicular distance between fixes and their assigned
arcs. Route arcs can receive no fix (passed between samples) or many.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from waypoint.geo import point_segment
from waypoint.io import TripFormatError
from waypoint.network import RoadNetwork


def load_route(directory: Path, trip_id: str, n_arcs: int) -> np.ndarray:
    path = directory / trip_id / f"{trip_id}.route"
    if not path.is_file():
        raise FileNotFoundError(f"No reference route for trip {trip_id}: {path}")
    try:
        route = pd.read_csv(path, sep=r"\s+", header=None, dtype=np.int64).iloc[:, 0].to_numpy()
    except pd.errors.EmptyDataError as exc:
        raise TripFormatError(f"Empty route file: {path}") from exc
    if route.size == 0:
        raise TripFormatError(f"Empty route file: {path}")
    if route.min() < 0 or route.max() >= n_arcs:
        raise TripFormatError(f"Route {trip_id} references arcs outside 0..{n_arcs - 1}")
    return route


@dataclass
class Alignment:
    ref_arc: np.ndarray  # reference arc per fix
    route_pos: np.ndarray  # index into the route
    residual_m: np.ndarray  # distance from fix to its reference arc
    t: np.ndarray  # projection fraction on the reference arc


def align_route(
    px: np.ndarray, py: np.ndarray, network: RoadNetwork, route: np.ndarray, chunk: int = 512
) -> Alignment:
    """Monotone alignment of fixes to route positions (dynamic programming)."""
    n, m = px.size, route.size
    ax = network.node_x[network.arc_from[route]]
    ay = network.node_y[network.arc_from[route]]
    bx = network.node_x[network.arc_to[route]]
    by = network.node_y[network.arc_to[route]]

    back = np.empty((n, m), dtype=np.int32)
    idx = np.arange(m, dtype=np.int32)
    prev = None
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        d, _, _ = point_segment(
            px[start:stop, None], py[start:stop, None], ax[None], ay[None], bx[None], by[None]
        )
        for row in range(stop - start):
            i = start + row
            if prev is None:
                cur = d[row].copy()
                back[i] = idx
            else:
                run_min = np.minimum.accumulate(prev)
                # index of the running minimum (latest position on ties)
                arg = np.maximum.accumulate(np.where(prev == run_min, idx, 0))
                cur = d[row] + run_min
                back[i] = arg
            prev = cur

    assert prev is not None
    pos = np.empty(n, dtype=np.int64)
    pos[-1] = int(np.argmin(prev))
    for i in range(n - 1, 0, -1):
        pos[i - 1] = back[i, pos[i]]

    arcs = route[pos]
    resid, t, _ = point_segment(px, py, ax[pos], ay[pos], bx[pos], by[pos])
    return Alignment(ref_arc=arcs, route_pos=pos, residual_m=resid, t=t)


@dataclass
class ReferenceLabels:
    """Per-fix reference arcs plus a flag saying whether each label is usable."""

    alignment: Alignment
    reliable: np.ndarray  # fix-level: residual <= far threshold and trip usable
    far_frac: float
    trip_usable: bool


def reference_labels(
    px: np.ndarray,
    py: np.ndarray,
    network: RoadNetwork,
    route: np.ndarray,
    far_threshold_m: float,
    max_trip_far_frac: float,
) -> ReferenceLabels:
    al = align_route(px, py, network, route)
    near = al.residual_m <= far_threshold_m
    far_frac = float(1.0 - near.mean())
    usable = far_frac <= max_trip_far_frac
    return ReferenceLabels(al, near & usable, far_frac, usable)
