"""Label-free inference: trip folder -> candidate table -> probabilities -> route.

Nothing in this module reads reference routes. ``tests/test_api_and_leakage.py``
checks that predictions are identical with and without the ``.route`` file.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from waypoint.candidates import generate_candidates
from waypoint.config import Config, HMMConfig
from waypoint.context import TripContext
from waypoint.features import compute_features
from waypoint.hmm import DecodeResult, build_lattice, viterbi

MODEL_FILE = "model.joblib"
META_FILE = "model_meta.json"
DECODER_FILE = "decoder.json"


def candidate_table(ctx: TripContext, cfg: Config) -> pd.DataFrame:
    """Candidates (obs, arc, dist, t, order) joined with their features."""
    cc = cfg.candidates
    cands = generate_candidates(
        ctx.index, ctx.x, ctx.y, cc.radius_m, cc.k_nearest, cc.fallback_search_m
    )
    feats = compute_features(ctx, cands, cfg.features)
    return pd.concat([cands, feats], axis=1)


def classifier_argmax(table: pd.DataFrame, prob: np.ndarray, n_obs: int) -> np.ndarray:
    """Highest-probability candidate arc per fix (-1 where there is none)."""
    pred = np.full(n_obs, -1, dtype=np.int64)
    if len(table) == 0:
        return pred
    order = np.lexsort((-prob, table["obs"].to_numpy()))
    obs_sorted = table["obs"].to_numpy()[order]
    first = np.r_[True, obs_sorted[1:] != obs_sorted[:-1]]
    pred[obs_sorted[first]] = table["arc"].to_numpy()[order][first]
    return pred


@dataclass
class TrainedModel:
    estimator: Any
    features: list[str]
    meta: dict[str, Any]

    def predict_proba(self, table: pd.DataFrame) -> np.ndarray:
        if len(table) == 0:
            return np.zeros(0)
        X = table[self.features].to_numpy(dtype=np.float32)
        return self.estimator.predict_proba(X)[:, 1]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.estimator, directory / MODEL_FILE, compress=3)
        (directory / META_FILE).write_text(
            json.dumps({**self.meta, "features": self.features}, indent=2), "utf-8"
        )

    @classmethod
    def load(cls, directory: Path) -> TrainedModel:
        model_path, meta_path = directory / MODEL_FILE, directory / META_FILE
        if not model_path.is_file() or not meta_path.is_file():
            raise FileNotFoundError(
                f"No trained model in {directory}; run `python -m waypoint tune` and `export` first"
            )
        meta = json.loads(meta_path.read_text("utf-8"))
        return cls(joblib.load(model_path), list(meta["features"]), meta)


def load_decoder_config(directory: Path, default: HMMConfig) -> HMMConfig:
    path = directory / DECODER_FILE
    if not path.is_file():
        return default
    params = json.loads(path.read_text("utf-8"))["params"]
    return default.model_copy(update=params)


@dataclass
class Prediction:
    trip_id: str
    pred_arc: np.ndarray  # HMM/Viterbi arc per fix, -1 = unmatched
    clf_arc: np.ndarray  # classifier-only argmax per fix
    decode: DecodeResult
    n_candidates: int
    timings_ms: dict[str, float] = field(default_factory=dict)


def predict_trip(
    ctx: TripContext, model: TrainedModel, cfg: Config, hmm_cfg: HMMConfig
) -> Prediction:
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    table = candidate_table(ctx, cfg)
    t1 = time.perf_counter()
    prob = model.predict_proba(table)
    t2 = time.perf_counter()
    lattice = build_lattice(ctx, table, prob, hmm_cfg)
    t3 = time.perf_counter()
    decoded = viterbi(lattice, hmm_cfg)
    t4 = time.perf_counter()
    timings.update(
        candidates_features=(t1 - t0) * 1000,
        classifier=(t2 - t1) * 1000,
        lattice=(t3 - t2) * 1000,
        viterbi=(t4 - t3) * 1000,
        total=(t4 - t0) * 1000,
    )
    return Prediction(
        trip_id=ctx.trip_id,
        pred_arc=decoded.arcs,
        clf_arc=classifier_argmax(table, prob, ctx.trip.n_obs),
        decode=decoded,
        n_candidates=len(table),
        timings_ms={k: round(v, 2) for k, v in timings.items()},
    )
