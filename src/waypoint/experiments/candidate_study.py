"""Candidate miss rate and set size as functions of radius R and K.

Training trips only. A fix is a miss when its reference arc is not in its
candidate set. All fixes of trips with a usable reference are counted,
including fixes far from their reference arc: filtering on the residual
would make every radius above the filter threshold look perfect.
"""

from __future__ import annotations

import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from waypoint.config import Config
from waypoint.context import TripContext
from waypoint.io import discover_trips
from waypoint.reference import load_route, reference_labels
from waypoint.runlog import run_stage

log = logging.getLogger(__name__)


def _trip_grid(directory, trip_id: str, cfg: Config) -> pd.DataFrame:
    ctx = TripContext.load(directory, trip_id, cfg)
    route = load_route(directory, trip_id, ctx.network.n_arcs)
    ref = reference_labels(
        ctx.x,
        ctx.y,
        ctx.network,
        route,
        cfg.reference.far_threshold_m,
        cfg.reference.max_trip_far_frac,
    )
    radii = np.asarray(cfg.candidates.study_radii_m, dtype=float)
    ks = np.asarray(cfg.candidates.study_k)
    hits = ctx.index.nearby(
        ctx.x, ctx.y, float(radii.max()), int(ks.max()), cfg.candidates.fallback_search_m
    )
    df = pd.DataFrame({"obs": hits.obs, "arc": hits.arc, "dist": hits.dist})
    df = df.sort_values(["obs", "dist", "arc"], kind="stable")
    df["order"] = df.groupby("obs").cumcount()

    n = ctx.trip.n_obs
    ref_arc = ref.alignment.ref_arc
    is_ref = df["arc"].to_numpy() == ref_arc[df["obs"].to_numpy()]
    ref_rows = df[is_ref]
    ref_dist = np.full(n, np.inf)
    ref_order = np.full(n, np.iinfo(np.int64).max)
    ref_dist[ref_rows["obs"].to_numpy()] = ref_rows["dist"].to_numpy()
    ref_order[ref_rows["obs"].to_numpy()] = ref_rows["order"].to_numpy()
    n_avail = np.bincount(df["obs"], minlength=n)

    rows = []
    mask = np.full(n, ref.trip_usable)
    far = ref.alignment.residual_m > cfg.reference.far_threshold_m
    obs_ids = df["obs"].to_numpy()
    dist = df["dist"].to_numpy()
    for r in radii:
        within = np.bincount(obs_ids[dist <= r], minlength=n)
        for k in ks:
            covered = (ref_dist <= r) | (ref_order < k)
            size = np.maximum(within, np.minimum(k, n_avail))
            rows.append(
                {
                    "trip_id": trip_id,
                    "radius_m": r,
                    "k": int(k),
                    "fixes": int(mask.sum()),
                    "misses": int((~covered & mask).sum()),
                    "misses_far_ref": int((~covered & mask & far).sum()),
                    "candidates": int(size[mask].sum()),
                    "max_candidates": int(size.max()),
                }
            )
    return pd.DataFrame(rows)


def choose(grid: pd.DataFrame, tolerance_pp: float = 0.25) -> pd.Series:
    """Smallest mean set size whose miss rate is within ``tolerance_pp``
    percentage points of the best miss rate on the grid."""
    best = grid["miss_rate"].min()
    ok = grid[grid["miss_rate"] <= best + tolerance_pp / 100.0]
    return ok.sort_values(["mean_candidates", "miss_rate"]).iloc[0]


def run(cfg: Config) -> None:
    out = cfg.results_dir / "candidates"
    out.mkdir(parents=True, exist_ok=True)
    with run_stage("candidates", cfg) as rec:
        ids = discover_trips(cfg.train_dir)
        parts = Parallel(n_jobs=-1)(delayed(_trip_grid)(cfg.train_dir, t, cfg) for t in ids)
        per_trip = pd.concat(parts, ignore_index=True)
        per_trip.to_csv(out / "grid_per_trip.csv", index=False)
        grid = per_trip.groupby(["radius_m", "k"], as_index=False)[
            ["fixes", "misses", "misses_far_ref", "candidates"]
        ].sum()
        grid["miss_rate"] = grid["misses"] / grid["fixes"]
        grid["mean_candidates"] = grid["candidates"] / grid["fixes"]
        grid.to_csv(out / "grid.csv", index=False)
        pick = choose(grid)
        choice = {
            "radius_m": float(pick["radius_m"]),
            "k_nearest": int(pick["k"]),
            "miss_rate": float(pick["miss_rate"]),
            "mean_candidates": float(pick["mean_candidates"]),
            "best_miss_rate_on_grid": float(grid["miss_rate"].min()),
            "misses_with_far_reference_frac": float(
                pick["misses_far_ref"] / max(1, pick["misses"])
            ),
            "rule": "smallest mean candidate count with miss rate within 0.25 pp of the grid minimum",
            "configured_radius_m": cfg.candidates.radius_m,
            "configured_k": cfg.candidates.k_nearest,
        }
        (out / "choice.json").write_text(json.dumps(choice, indent=2), "utf-8")
        rec.extra["choice"] = choice
        if (choice["radius_m"], choice["k_nearest"]) != (
            cfg.candidates.radius_m,
            cfg.candidates.k_nearest,
        ):
            log.warning(
                "configured R=%s K=%s differ from the study's choice R=%s K=%s; update configs/default.yaml",
                cfg.candidates.radius_m,
                cfg.candidates.k_nearest,
                choice["radius_m"],
                choice["k_nearest"],
            )
        _plot(grid, choice, out)


def _plot(grid: pd.DataFrame, choice: dict, out) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    cmap = plt.get_cmap("viridis")
    ks = sorted(grid["k"].unique())
    for i, k in enumerate(ks):
        g = grid[grid["k"] == k].sort_values("radius_m")
        color = cmap(i / max(1, len(ks) - 1))
        axes[0].plot(
            g["radius_m"], g["miss_rate"] * 100, marker="o", ms=3, color=color, label=f"K={k}"
        )
        axes[1].plot(
            g["mean_candidates"],
            g["miss_rate"] * 100,
            marker="o",
            ms=3,
            color=color,
            label=f"K={k}",
        )
    for ax in axes:
        ax.set_yscale("log")
        ax.axhline(choice["miss_rate"] * 100, color="#dc2626", ls=":", lw=1)
    axes[0].set(
        xlabel="radius R (m)",
        ylabel="candidate miss rate (%, log)",
        title="Miss rate vs radius (train trips)",
    )
    axes[1].scatter(
        [choice["mean_candidates"]],
        [choice["miss_rate"] * 100],
        s=120,
        facecolors="none",
        edgecolors="#dc2626",
        lw=2,
        zorder=5,
        label=f"chosen R={choice['radius_m']:g}, K={choice['k_nearest']}",
    )
    axes[1].set(
        xlabel="mean candidates per fix",
        ylabel="candidate miss rate (%, log)",
        title="Miss rate vs candidate set size",
    )
    axes[0].legend(fontsize=8, ncol=2)
    axes[1].legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "candidate_miss_rate.png", dpi=150)
    plt.close(fig)
