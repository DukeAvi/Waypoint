"""Everything the API needs, loaded once at startup."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from waypoint.config import Config
from waypoint.context import TripContext
from waypoint.evaluation import score_trip
from waypoint.inference import TrainedModel, load_decoder_config, predict_trip
from waypoint.io import discover_trips
from waypoint.viz.maps import chain_arcs, nearby_network_arcs

log = logging.getLogger(__name__)


class TripNotFound(KeyError):
    pass


@dataclass
class LoadedTrip:
    ctx: TripContext
    lock: threading.Lock = field(default_factory=threading.Lock)


def _round(values: np.ndarray, nd: int = 6) -> list[float]:
    return np.round(values, nd).tolist()


class WaypointService:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.started = time.time()
        self.model = TrainedModel.load(cfg.artifacts_dir)
        self.hmm_cfg = load_decoder_config(cfg.artifacts_dir, cfg.hmm)
        self.serve_dir = cfg.serve_dir
        self.trips: dict[str, LoadedTrip] = {}
        for trip_id in discover_trips(self.serve_dir):
            ctx = TripContext.load(self.serve_dir, trip_id, cfg)
            _ = ctx.index  # build the spatial index now, not on the first request
            self.trips[trip_id] = LoadedTrip(ctx)
        log.info(
            "loaded model %s, decoder config and %d trips from %s",
            self.model.meta.get("model"),
            len(self.trips),
            self.serve_dir,
        )

    @property
    def model_info(self) -> dict[str, Any]:
        m = self.model.meta
        return {
            "name": m.get("model"),
            "family": m.get("family"),
            "params_source": m.get("params_source"),
            "features": len(self.model.features),
        }

    def trip_summaries(self) -> list[dict[str, Any]]:
        out = []
        for trip_id, lt in sorted(self.trips.items()):
            tr = lt.ctx.trip
            out.append(
                {
                    "trip_id": trip_id,
                    "fixes": tr.n_obs,
                    "duration_s": float(tr.t[-1] - tr.t[0]),
                    "network_arcs": tr.n_arcs,
                    "center": (float(np.mean(tr.lat)), float(np.mean(tr.lon))),
                }
            )
        return out

    def predict(self, trip_id: str) -> dict[str, Any]:
        lt = self.trips.get(trip_id)
        if lt is None:
            raise TripNotFound(trip_id)
        with lt.lock:  # shortest-path caches are per trip and not thread-safe
            ctx = lt.ctx
            pred = predict_trip(ctx, self.model, self.cfg, self.hmm_cfg)
            # Prediction is complete before the reference is opened.
            t0 = time.perf_counter()
            metrics = score_trip(self.serve_dir, ctx, pred, self.cfg)
            pred.timings_ms["scoring"] = round((time.perf_counter() - t0) * 1000, 2)
            geo = self._geometry(ctx, pred)
        return {
            "trip_id": trip_id,
            "model": self.model_info,
            "fixes": ctx.trip.n_obs,
            "candidates": pred.n_candidates,
            "predicted_arcs": pred.pred_arc.tolist(),
            "decoder_events": pred.decode.counts(),
            "metrics": metrics,
            "timings_ms": pred.timings_ms,
            **geo,
        }

    def _geometry(self, ctx: TripContext, pred) -> dict[str, Any]:
        tr, net = ctx.trip, ctx.network
        lon, lat = tr.node_lon, tr.node_lat
        features = []
        for k, seg in enumerate(pred.decode.route_segments):
            for run in chain_arcs(seg, net.arc_from, net.arc_to):
                features.append(
                    {
                        "type": "Feature",
                        "properties": {"segment": k},
                        "geometry": {
                            "type": "LineString",
                            "coordinates": [
                                [round(float(lon[n]), 6), round(float(lat[n]), 6)] for n in run
                            ],
                        },
                    }
                )
        arcs = nearby_network_arcs(ctx, self.cfg.api.network_context_m)
        network = {
            "type": "MultiLineString",
            "coordinates": [
                [
                    [round(float(lon[net.arc_from[a]]), 6), round(float(lat[net.arc_from[a]]), 6)],
                    [round(float(lon[net.arc_to[a]]), 6), round(float(lat[net.arc_to[a]]), 6)],
                ]
                for a in arcs
            ],
        }
        gps = {
            "type": "LineString",
            "coordinates": np.column_stack([np.round(tr.lon, 6), np.round(tr.lat, 6)]).tolist(),
            "properties": {"t": _round(tr.t, 3)},
        }
        return {
            "gps": gps,
            "route": {"type": "FeatureCollection", "features": features},
            "network": network,
        }
