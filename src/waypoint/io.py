"""Trip discovery, parsing and validation.

This module never reads ``.route`` files. Reference routes live in
:mod:`waypoint.reference`, which the inference path does not import.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


class TripFormatError(ValueError):
    """A trip folder is missing files or contains unusable data."""


@dataclass(frozen=True)
class CleaningReport:
    raw_rows: int
    non_finite: int
    out_of_range: int
    duplicate_timestamps: int
    reordered: bool
    kept_rows: int

    def as_dict(self) -> dict[str, int | bool]:
        return dict(self.__dict__)


@dataclass
class Trip:
    """One trip: GPS track and its road network. No reference data."""

    trip_id: str
    folder: Path
    lon: np.ndarray
    lat: np.ndarray
    t: np.ndarray
    row_id: np.ndarray  # original row index in the .track file
    node_lon: np.ndarray
    node_lat: np.ndarray
    arc_from: np.ndarray
    arc_to: np.ndarray
    report: CleaningReport
    meta: dict[str, object] = field(default_factory=dict)

    @property
    def n_obs(self) -> int:
        return int(self.t.size)

    @property
    def n_nodes(self) -> int:
        return int(self.node_lon.size)

    @property
    def n_arcs(self) -> int:
        return int(self.arc_from.size)


def discover_trips(directory: Path) -> list[str]:
    """Trip ids in a split directory: subfolders holding <id>.track."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Trip directory not found: {directory}")
    ids = [p.name for p in sorted(directory.iterdir()) if (p / f"{p.name}.track").is_file()]
    if not ids:
        raise TripFormatError(f"No trip folders with <id>/<id>.track under {directory}")
    return ids


def _read_table(path: Path, ncols: int, dtype: type) -> np.ndarray:
    if not path.is_file():
        raise TripFormatError(f"Missing file: {path}")
    try:
        df = pd.read_csv(path, sep=r"\s+", header=None, engine="c", dtype=np.float64)
    except pd.errors.EmptyDataError as exc:
        raise TripFormatError(f"Empty file: {path}") from exc
    if df.shape[1] != ncols:
        raise TripFormatError(f"{path.name}: expected {ncols} columns, found {df.shape[1]}")
    arr = df.to_numpy()
    if dtype is np.int64:
        if not np.all(np.isfinite(arr)) or not np.all(arr == np.round(arr)):
            raise TripFormatError(f"{path.name}: expected integer ids")
        return arr.astype(np.int64)
    return arr


def clean_track(
    raw: np.ndarray,
    lon_range: tuple[float, float] = (-180.0, 180.0),
    lat_range: tuple[float, float] = (-80.0, 84.0),
) -> tuple[np.ndarray, np.ndarray, CleaningReport]:
    """Drop unusable fixes, sort by time, drop repeated timestamps.

    Returns the cleaned (n, 3) array, the original row ids and a report.
    """
    n_raw = raw.shape[0]
    row_id = np.arange(n_raw)
    finite = np.all(np.isfinite(raw), axis=1)
    lon, lat = raw[:, 0], raw[:, 1]
    in_range = (
        (lon >= lon_range[0])
        & (lon <= lon_range[1])
        & (lat >= lat_range[0])
        & (lat <= lat_range[1])
    )
    keep = finite & in_range
    non_finite = int((~finite).sum())
    out_of_range = int((finite & ~in_range).sum())
    data, row_id = raw[keep], row_id[keep]

    order = np.argsort(data[:, 2], kind="stable")
    reordered = bool(np.any(order != np.arange(order.size)))
    data, row_id = data[order], row_id[order]

    dup = np.zeros(data.shape[0], dtype=bool)
    if data.shape[0] > 1:
        dup[1:] = np.diff(data[:, 2]) == 0
    data, row_id = data[~dup], row_id[~dup]

    report = CleaningReport(
        raw_rows=n_raw,
        non_finite=non_finite,
        out_of_range=out_of_range,
        duplicate_timestamps=int(dup.sum()),
        reordered=reordered,
        kept_rows=int(data.shape[0]),
    )
    return data, row_id, report


def load_trip(
    directory: Path,
    trip_id: str,
    lon_range: tuple[float, float] = (-180.0, 180.0),
    lat_range: tuple[float, float] = (-80.0, 84.0),
) -> Trip:
    """Load and validate one trip folder (track + network only)."""
    folder = directory / trip_id
    raw = _read_table(folder / f"{trip_id}.track", 3, np.float64)
    nodes = _read_table(folder / f"{trip_id}.nodes", 2, np.float64)
    arcs = _read_table(folder / f"{trip_id}.arcs", 2, np.int64)

    track, row_id, report = clean_track(raw, lon_range, lat_range)
    if report.kept_rows < 2:
        raise TripFormatError(f"Trip {trip_id}: fewer than 2 usable GPS fixes")
    if not np.all(np.isfinite(nodes)):
        raise TripFormatError(f"Trip {trip_id}: non-finite node coordinates")
    if arcs.size == 0:
        raise TripFormatError(f"Trip {trip_id}: road network has no arcs")
    if arcs.min() < 0 or arcs.max() >= nodes.shape[0]:
        raise TripFormatError(
            f"Trip {trip_id}: arc endpoints outside node table (0..{nodes.shape[0] - 1})"
        )
    if report.kept_rows < report.raw_rows:
        log.warning("trip %s: kept %d of %d fixes", trip_id, report.kept_rows, report.raw_rows)

    return Trip(
        trip_id=trip_id,
        folder=folder,
        lon=track[:, 0].copy(),
        lat=track[:, 1].copy(),
        t=track[:, 2].copy(),
        row_id=row_id,
        node_lon=nodes[:, 0].copy(),
        node_lat=nodes[:, 1].copy(),
        arc_from=arcs[:, 0].copy(),
        arc_to=arcs[:, 1].copy(),
        report=report,
    )
