"""A loaded trip in projected coordinates, ready for candidates and features."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from waypoint.candidates import CandidateIndex
from waypoint.config import Config
from waypoint.geo import Projector, choose_projector
from waypoint.io import Trip, load_trip
from waypoint.network import RoadNetwork, ShortestPaths


@dataclass
class TripContext:
    trip: Trip
    projector: Projector
    network: RoadNetwork
    x: np.ndarray
    y: np.ndarray
    densify_step_m: float

    @classmethod
    def build(cls, trip: Trip, cfg: Config) -> TripContext:
        projector = choose_projector(trip.lon, trip.lat, cfg.crs.epsg)
        network = RoadNetwork.from_trip(trip, projector)
        x, y = projector.forward(trip.lon, trip.lat)
        return cls(trip, projector, network, x, y, cfg.candidates.densify_step_m)

    @classmethod
    def load(cls, directory: Path, trip_id: str, cfg: Config) -> TripContext:
        trip = load_trip(directory, trip_id, cfg.loading.lon_range, cfg.loading.lat_range)
        return cls.build(trip, cfg)

    @property
    def trip_id(self) -> str:
        return self.trip.trip_id

    @property
    def t(self) -> np.ndarray:
        return self.trip.t

    @cached_property
    def index(self) -> CandidateIndex:
        return CandidateIndex(self.network, self.densify_step_m)

    @cached_property
    def paths(self) -> ShortestPaths:
        return ShortestPaths(self.network)
