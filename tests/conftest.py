"""Synthetic trips on a small grid network, so tests need no real data."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest

from waypoint.config import Config, load_config
from waypoint.geo import Projector, utm_epsg

ORIGIN = (8.60, 49.85)  # lon, lat (UTM 32N)
SPACING = 100.0
N = 6  # 6 x 6 grid of nodes


def grid_network(projector: Projector) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nodes (lon, lat) and two-way arcs of an N x N grid with SPACING metres."""
    ox, oy = projector.forward(np.array([ORIGIN[0]]), np.array([ORIGIN[1]]))
    ii, jj = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    x = ox[0] + jj.ravel() * SPACING
    y = oy[0] + ii.ravel() * SPACING
    lon, lat = projector.inverse(x, y)
    arcs = []
    for i in range(N):
        for j in range(N):
            u = i * N + j
            if j + 1 < N:
                arcs += [(u, u + 1), (u + 1, u)]
            if i + 1 < N:
                arcs += [(u, u + N), (u + N, u)]
    return lon, lat, np.array(arcs)


def arc_id(arcs: np.ndarray, u: int, v: int) -> int:
    return int(np.flatnonzero((arcs[:, 0] == u) & (arcs[:, 1] == v))[0])


def drive(projector: Projector, node_path: list[int], speed: float, noise: float, seed: int):
    """Simulate a 1 Hz drive along a node path; returns lon, lat, t and true arc per fix."""
    lon, lat, arcs = grid_network(projector)
    x, y = projector.forward(lon, lat)
    rng = np.random.default_rng(seed)
    px, py, truth = [], [], []
    for u, v in itertools.pairwise(node_path):
        steps = int(SPACING / speed)
        for k in range(steps):
            f = k / steps
            px.append(x[u] + f * (x[v] - x[u]))
            py.append(y[u] + f * (y[v] - y[u]))
            truth.append(arc_id(arcs, u, v))
    px = np.array(px) + rng.normal(0, noise, len(px))
    py = np.array(py) + rng.normal(0, noise, len(py))
    tlon, tlat = projector.inverse(px, py)
    return tlon, tlat, np.arange(1, len(px) + 1, dtype=float), np.array(truth)


PATH = [0, 1, 2, 8, 14, 15, 16, 22, 28, 29]  # an L-shaped drive through the grid


def write_trip(
    root: Path, trip_id: str, *, seed: int = 0, noise: float = 4.0, with_route: bool = True
) -> np.ndarray:
    projector = Projector(utm_epsg(*ORIGIN))
    lon, lat, arcs = grid_network(projector)
    tlon, tlat, t, truth = drive(projector, PATH, speed=10.0, noise=noise, seed=seed)
    folder = root / trip_id
    folder.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        folder / f"{trip_id}.track", np.column_stack([tlon, tlat, t]), fmt="%.7f", delimiter="\t"
    )
    np.savetxt(folder / f"{trip_id}.nodes", np.column_stack([lon, lat]), fmt="%.7f", delimiter="\t")
    np.savetxt(folder / f"{trip_id}.arcs", arcs, fmt="%d", delimiter="\t")
    if with_route:
        route = [arc_id(arcs, u, v) for u, v in itertools.pairwise(PATH)]
        np.savetxt(folder / f"{trip_id}.route", np.array(route), fmt="%d")
    return truth


@pytest.fixture
def data_root(tmp_path: Path) -> Path:
    for split, ids in (
        ("train", ["00000001", "00000002", "00000003"]),
        ("student_test", ["00000010"]),
    ):
        for k, trip_id in enumerate(ids):
            write_trip(tmp_path / "data" / split, trip_id, seed=k + (10 if split != "train" else 0))
    return tmp_path / "data"


@pytest.fixture
def cfg(tmp_path: Path, data_root: Path) -> Config:
    base = load_config()
    return base.model_copy(
        update={
            "paths": base.paths.model_copy(
                update={
                    "data_root": data_root,
                    "results": tmp_path / "results",
                    "artifacts": tmp_path / "artifacts",
                }
            ),
            "api": base.api.model_copy(update={"log_file": tmp_path / "results" / "server.log"}),
        }
    )
