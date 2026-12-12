"""Labelled candidate tables, cached to parquet per split."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from waypoint.config import Config
from waypoint.context import TripContext
from waypoint.features import ALL_FEATURES
from waypoint.inference import candidate_table
from waypoint.io import discover_trips
from waypoint.reference import load_route, reference_labels

log = logging.getLogger(__name__)


def _trip_tables(directory: Path, trip_id: str, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    ctx = TripContext.load(directory, trip_id, cfg)
    table = candidate_table(ctx, cfg)
    route = load_route(directory, trip_id, ctx.network.n_arcs)
    ref = reference_labels(
        ctx.x,
        ctx.y,
        ctx.network,
        route,
        cfg.reference.far_threshold_m,
        cfg.reference.max_trip_far_frac,
    )
    ref_arc = ref.alignment.ref_arc
    obs = table["obs"].to_numpy()
    table["label"] = (table["arc"].to_numpy() == ref_arc[obs]).astype(np.int8)
    table["reliable"] = ref.reliable[obs]
    table.insert(0, "trip_id", trip_id)
    for col in [*ALL_FEATURES, "dist", "t"]:
        table[col] = table[col].astype(np.float32)

    n = ctx.trip.n_obs
    n_cand = np.bincount(obs, minlength=n)
    hit = np.zeros(n, dtype=bool)
    hit[obs[table["label"].to_numpy() == 1]] = True
    fixes = pd.DataFrame(
        {
            "trip_id": trip_id,
            "obs": np.arange(n),
            "t": ctx.t,
            "ref_arc": ref_arc,
            "route_pos": ref.alignment.route_pos,
            "residual_m": ref.alignment.residual_m.astype(np.float32),
            "reliable": ref.reliable,
            "trip_usable": ref.trip_usable,
            "n_candidates": n_cand,
            "ref_in_candidates": hit,
        }
    )
    return table, fixes


def cache_paths(cfg: Config, split: str) -> tuple[Path, Path]:
    base = cfg.results_dir / "cache"
    return base / f"{split}_candidates.parquet", base / f"{split}_fixes.parquet"


def build_split(cfg: Config, split: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    directory = cfg.split_dir(split)
    ids = discover_trips(directory)
    parts = Parallel(n_jobs=-1)(delayed(_trip_tables)(directory, t, cfg) for t in ids)
    table = pd.concat([p[0] for p in parts], ignore_index=True)
    fixes = pd.concat([p[1] for p in parts], ignore_index=True)
    cand_path, fix_path = cache_paths(cfg, split)
    cand_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(cand_path, index=False)
    fixes.to_parquet(fix_path, index=False)
    log.info("%s: %d trips, %d fixes, %d candidate rows", split, len(ids), len(fixes), len(table))
    return table, fixes


@dataclass
class SplitData:
    table: pd.DataFrame  # candidate rows
    fixes: pd.DataFrame  # one row per fix

    @property
    def groups(self) -> np.ndarray:
        return self.table["trip_id"].to_numpy()


def load_split(cfg: Config, split: str) -> SplitData:
    cand_path, fix_path = cache_paths(cfg, split)
    if not cand_path.is_file():
        raise FileNotFoundError(f"{cand_path} missing; run `python -m waypoint features` first")
    return SplitData(pd.read_parquet(cand_path), pd.read_parquet(fix_path))
