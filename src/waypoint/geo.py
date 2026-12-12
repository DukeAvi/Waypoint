"""Coordinate reference systems and planar segment geometry (metres)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from pyproj import CRS, Transformer


def utm_epsg(lon: float, lat: float) -> int:
    """EPSG code of the WGS84 UTM zone containing (lon, lat)."""
    if not (-180.0 <= lon <= 180.0 and -80.0 <= lat <= 84.0):
        raise ValueError(f"Coordinate outside UTM coverage: lon={lon}, lat={lat}")
    zone = int((lon + 180.0) // 6.0) + 1
    zone = min(zone, 60)
    return (32600 if lat >= 0 else 32700) + zone


@lru_cache(maxsize=16)
def _transformers(epsg: int) -> tuple[Transformer, Transformer]:
    crs = CRS.from_epsg(epsg)
    fwd = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    inv = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    return fwd, inv


@dataclass(frozen=True)
class Projector:
    """Lon/lat <-> projected metres for one EPSG code (always lon, lat order)."""

    epsg: int

    def forward(self, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, y = _transformers(self.epsg)[0].transform(np.asarray(lon), np.asarray(lat))
        return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)

    def inverse(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lon, lat = _transformers(self.epsg)[1].transform(np.asarray(x), np.asarray(y))
        return np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)


def choose_projector(lon: np.ndarray, lat: np.ndarray, epsg: int | str = "auto") -> Projector:
    if epsg == "auto":
        return Projector(utm_epsg(float(np.median(lon)), float(np.median(lat))))
    return Projector(int(epsg))


def point_segment(
    px: np.ndarray,
    py: np.ndarray,
    ax: np.ndarray,
    ay: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distance from points to segments AB, broadcasting elementwise.

    Returns (distance, clamped fraction t in [0, 1], unclamped fraction).
    Degenerate segments (A == B) return the distance to A and t = 0.
    """
    dx, dy = bx - ax, by - ay
    len2 = dx * dx + dy * dy
    safe = np.where(len2 > 0, len2, 1.0)
    raw_t = np.where(len2 > 0, ((px - ax) * dx + (py - ay) * dy) / safe, 0.0)
    t = np.clip(raw_t, 0.0, 1.0)
    qx, qy = ax + t * dx, ay + t * dy
    dist = np.hypot(px - qx, py - qy)
    return dist, t, raw_t


def bearing_deg(dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Compass bearing in degrees, clockwise from grid north, in [0, 360)."""
    return np.degrees(np.arctan2(dx, dy)) % 360.0


def angle_diff_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Absolute smallest difference between two bearings, in [0, 180]."""
    d = np.abs(np.asarray(a) - np.asarray(b)) % 360.0
    return np.minimum(d, 360.0 - d)
