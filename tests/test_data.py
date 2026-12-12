"""Loaders, cleaning, projection, network and reference alignment."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from waypoint.context import TripContext
from waypoint.geo import (
    Projector,
    angle_diff_deg,
    bearing_deg,
    choose_projector,
    point_segment,
    utm_epsg,
)
from waypoint.io import TripFormatError, clean_track, discover_trips, load_trip
from waypoint.network import ShortestPaths
from waypoint.reference import align_route, load_route, reference_labels

from .conftest import PATH, write_trip


def test_discover_and_load(data_root: Path) -> None:
    ids = discover_trips(data_root / "train")
    assert ids == ["00000001", "00000002", "00000003"]
    trip = load_trip(data_root / "train", ids[0])
    assert trip.n_obs > 50 and trip.n_nodes == 36 and trip.n_arcs == 120
    assert trip.lon.dtype == np.float64 and trip.arc_from.dtype == np.int64
    assert np.all(np.diff(trip.t) > 0)


def test_clean_track_reports_every_drop() -> None:
    raw = np.array(
        [
            [8.6, 49.8, 3.0],
            [8.6, 49.8, 1.0],  # out of order
            [np.nan, 49.8, 2.0],  # non-finite
            [8.6, 95.0, 4.0],  # latitude out of range
            [8.6, 49.8, 3.0],  # duplicate timestamp
            [8.7, 49.9, 5.0],
        ]
    )
    data, row_id, rep = clean_track(raw)
    assert rep.non_finite == 1 and rep.out_of_range == 1 and rep.duplicate_timestamps == 1
    assert rep.reordered and rep.kept_rows == 3
    assert data[:, 2].tolist() == [1.0, 3.0, 5.0]
    assert row_id.tolist() == [1, 0, 5]


def test_bad_inputs_raise_clear_errors(tmp_path: Path) -> None:
    write_trip(tmp_path, "00000001")
    (tmp_path / "00000001" / "00000001.arcs").write_text("0 999\n")
    with pytest.raises(TripFormatError, match="outside node table"):
        load_trip(tmp_path, "00000001")
    (tmp_path / "00000001" / "00000001.nodes").unlink()
    with pytest.raises(TripFormatError, match="Missing file"):
        load_trip(tmp_path, "00000001")
    with pytest.raises(FileNotFoundError):
        discover_trips(tmp_path / "nope")


def test_utm_zone_and_round_trip() -> None:
    assert utm_epsg(8.6, 49.85) == 32632  # Darmstadt
    assert utm_epsg(-58.4, -34.6) == 32721  # Buenos Aires, southern hemisphere
    assert utm_epsg(37.6, 55.75) == 32637  # Moscow
    lon = np.array([8.60, 8.61, 8.62])
    lat = np.array([49.85, 49.86, 49.87])
    proj = choose_projector(lon, lat)
    x, y = proj.forward(lon, lat)
    lon2, lat2 = proj.inverse(x, y)
    assert np.allclose(lon, lon2, atol=1e-9) and np.allclose(lat, lat2, atol=1e-9)
    # 0.01 degree of latitude is about 1.11 km
    assert (
        abs(
            np.hypot(x[1] - x[0], y[1] - y[0])
            - np.hypot(0.01 * 111_320 * np.cos(np.radians(49.855)), 1113)
        )
        < 15
    )


def test_point_segment_and_angles() -> None:
    d, t, raw = point_segment(
        np.array([5.0, -3.0, 15.0]), np.array([4.0, 0.0, 0.0]), 0.0, 0.0, 10.0, 0.0
    )
    assert np.allclose(d, [4.0, 3.0, 5.0]) and np.allclose(t, [0.5, 0.0, 1.0]) and raw[1] < 0
    d, t, _ = point_segment(np.array([3.0]), np.array([4.0]), 0.0, 0.0, 0.0, 0.0)  # degenerate
    assert d[0] == pytest.approx(5.0) and t[0] == 0.0
    assert bearing_deg(np.array([0.0, 1.0]), np.array([1.0, 0.0])).tolist() == [0.0, 90.0]
    assert angle_diff_deg(np.array([350.0]), np.array([10.0]))[0] == pytest.approx(20.0)


def test_network_twins_components_paths(cfg) -> None:
    ctx = TripContext.load(cfg.train_dir, "00000001", cfg)
    net = ctx.network
    assert np.all(net.twin >= 0)  # every grid street is two-way
    assert np.all(net.arc_from[net.twin] == net.arc_to)
    comp = net.components()
    assert comp["weak_components"] == 1 and comp["isolated_nodes"] == 0
    sp = ShortestPaths(net)
    assert sp.distance(0, 35, 2000) == pytest.approx(1000, abs=1)  # 10 blocks of 100 m
    assert sp.distance(0, 35, 500) == np.inf  # beyond the bound
    path = sp.path_arcs(0, 2, 500)
    assert path is not None and net.arc_from[path[0]] == 0 and net.arc_to[path[-1]] == 2


def test_alignment_recovers_route_order(cfg) -> None:
    ctx = TripContext.load(cfg.train_dir, "00000001", cfg)
    route = load_route(cfg.train_dir, "00000001", ctx.network.n_arcs)
    al = align_route(ctx.x, ctx.y, ctx.network, route)
    assert np.all(np.diff(al.route_pos) >= 0)  # monotone
    assert set(al.ref_arc) == set(route)
    assert np.median(al.residual_m) < 6
    labels = reference_labels(ctx.x, ctx.y, ctx.network, route, 30.0, 0.25)
    assert labels.trip_usable and labels.reliable.mean() > 0.95
    assert len(PATH) - 1 == route.size


def test_alignment_flags_incomplete_route(tmp_path: Path, cfg) -> None:
    write_trip(tmp_path, "00000001")
    route_file = tmp_path / "00000001" / "00000001.route"
    route = np.loadtxt(route_file, dtype=int)
    np.savetxt(route_file, route[:2], fmt="%d")  # reference covers only the start
    ctx = TripContext.load(tmp_path, "00000001", cfg)
    labels = reference_labels(ctx.x, ctx.y, ctx.network, route[:2], 30.0, 0.25)
    assert not labels.trip_usable and not labels.reliable.any()


def test_projector_is_hashable_and_stable() -> None:
    assert Projector(32632) == Projector(32632)
