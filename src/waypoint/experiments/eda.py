"""Data inventory, quality checks, CRS, connectivity and reference alignment."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from waypoint.candidates import generate_candidates
from waypoint.config import Config
from waypoint.context import TripContext
from waypoint.io import discover_trips
from waypoint.reference import align_route, load_route
from waypoint.runlog import run_stage
from waypoint.viz.maps import COLORS, Layer, MapSpec, build_map, save_map, screenshot

log = logging.getLogger(__name__)


def _raw_column_check(folder: Path, trip_id: str) -> dict[str, object]:
    """Raw dtype and coordinate-order checks before any cleaning."""
    track = pd.read_csv(folder / f"{trip_id}.track", sep=r"\s+", header=None)
    nodes = pd.read_csv(folder / f"{trip_id}.nodes", sep=r"\s+", header=None)
    arcs = pd.read_csv(folder / f"{trip_id}.arcs", sep=r"\s+", header=None)
    route = pd.read_csv(folder / f"{trip_id}.route", sep=r"\s+", header=None)
    lon, lat = track[0].to_numpy(), track[1].to_numpy()
    in_nodes_bbox = (
        (lon >= nodes[0].min())
        & (lon <= nodes[0].max())
        & (lat >= nodes[1].min())
        & (lat <= nodes[1].max())
    )
    return {
        "track_dtypes": ",".join(str(d) for d in track.dtypes),
        "arcs_dtypes": ",".join(str(d) for d in arcs.dtypes),
        "route_dtypes": ",".join(str(d) for d in route.dtypes),
        "track_nan": int(track.isna().sum().sum()),
        "nodes_nan": int(nodes.isna().sum().sum()),
        "track_in_node_bbox_frac": float(in_nodes_bbox.mean()),
        "col0_abs_max": float(np.abs(lon).max()),
        "col1_abs_max": float(np.abs(lat).max()),
        "bytes_track": (folder / f"{trip_id}.track").stat().st_size,
        "bytes_nodes": (folder / f"{trip_id}.nodes").stat().st_size,
        "bytes_arcs": (folder / f"{trip_id}.arcs").stat().st_size,
        "bytes_route": (folder / f"{trip_id}.route").stat().st_size,
    }


def profile_trip(
    directory: Path, trip_id: str, cfg: Config
) -> tuple[dict[str, object], pd.DataFrame]:
    ctx = TripContext.load(directory, trip_id, cfg)
    trip, net = ctx.trip, ctx.network
    row: dict[str, object] = {"trip_id": trip_id}
    row.update(_raw_column_check(directory / trip_id, trip_id))
    row.update({f"clean_{k}": v for k, v in trip.report.as_dict().items()})

    dt = np.diff(trip.t)
    step = np.hypot(np.diff(ctx.x), np.diff(ctx.y))
    speed = np.divide(step, dt, out=np.zeros_like(step), where=dt > 0)
    row.update(
        n_obs=trip.n_obs,
        duration_s=float(trip.t[-1] - trip.t[0]),
        dt_median_s=float(np.median(dt)),
        dt_exact_1s_frac=float(np.mean(np.isclose(dt, 1.0))),
        dt_p99_s=float(np.percentile(dt, 99)),
        dt_max_s=float(dt.max()),
        gaps_over_5s=int((dt > 5).sum()),
        gaps_over_30s=int((dt > 30).sum()),
        path_km=float(step.sum() / 1000),
        speed_median_mps=float(np.median(speed)),
        speed_p99_mps=float(np.percentile(speed, 99)),
        speed_max_mps=float(speed.max()),
        jumps_over_70mps=int((speed > 70).sum()),
        lon_min=float(trip.lon.min()),
        lon_max=float(trip.lon.max()),
        lat_min=float(trip.lat.min()),
        lat_max=float(trip.lat.max()),
        extent_km=float(np.hypot(np.ptp(ctx.x), np.ptp(ctx.y)) / 1000),
        epsg=ctx.projector.epsg,
        n_nodes=net.n_nodes,
        n_arcs=net.n_arcs,
        self_loops=int((net.arc_from == net.arc_to).sum()),
        zero_length_arcs=int((net.arc_len == 0).sum()),
        arc_len_median_m=float(np.median(net.arc_len)),
        arc_len_max_m=float(net.arc_len.max()),
        twin_frac=float((net.twin >= 0).mean()),
    )
    comp = net.components()
    strong = comp.pop("strong_labels")
    row.update(comp)

    route = load_route(directory, trip_id, net.n_arcs)
    connected = net.arc_to[route[:-1]] == net.arc_from[route[1:]]
    largest_scc = np.bincount(strong).argmax()
    row.update(
        route_len=int(route.size),
        route_unique=int(np.unique(route).size),
        route_connected_frac=float(connected.mean()) if connected.size else np.nan,
        route_breaks=int((~connected).sum()),
        route_in_largest_scc_frac=float(np.mean(strong[net.arc_from[route]] == largest_scc)),
        route_km=float(net.arc_len[route].sum() / 1000),
    )

    al = align_route(ctx.x, ctx.y, net, route)
    # Order-free coverage: is each fix near *any* arc of the route?
    route_arcs = np.unique(route)
    near_any = ctx.index.arcs_within(ctx.x, ctx.y, cfg.reference.far_threshold_m)
    on_route = np.isin(near_any.arc, route_arcs)
    covered_fix = np.zeros(trip.n_obs, dtype=bool)
    covered_fix[near_any.obs[on_route]] = True
    nearest = generate_candidates(ctx.index, ctx.x, ctx.y, 0.0, 1, cfg.candidates.fallback_search_m)
    nearest_arc = np.full(trip.n_obs, -1)
    nearest_arc[nearest["obs"].to_numpy()] = nearest["arc"].to_numpy()
    twin_of_ref = net.twin[al.ref_arc]
    agree = nearest_arc == al.ref_arc
    agree_street = agree | (nearest_arc == twin_of_ref)
    far = al.residual_m > cfg.reference.far_threshold_m
    covered = np.zeros(route.size, dtype=bool)
    covered[al.route_pos] = True
    row.update(
        align_resid_median_m=float(np.median(al.residual_m)),
        align_resid_p95_m=float(np.percentile(al.residual_m, 95)),
        align_resid_max_m=float(al.residual_m.max()),
        align_far_frac=float(far.mean()),
        route_covers_fix_frac=float(covered_fix.mean()),
        align_nearest_agree=float(agree.mean()),
        align_nearest_street_agree=float(agree_street.mean()),
        route_positions_with_fix_frac=float(covered.mean()),
    )
    obs = pd.DataFrame(
        {
            "trip_id": trip_id,
            "dt_prev": np.r_[np.nan, dt],
            "speed_prev": np.r_[np.nan, speed],
            "residual_m": al.residual_m,
            "nearest_agree": agree,
            "nearest_street_agree": agree_street,
        }
    )
    return row, obs


def _figures(trips: pd.DataFrame, obs: pd.DataFrame, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    split_colors = {"train": "#2563eb", "student_test": "#ea580c"}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for split, g in trips.groupby("split"):
        axes[0].hist(g["n_obs"], bins=25, alpha=0.7, label=split, color=split_colors[split])
        axes[1].hist(g["n_arcs"] / 1000, bins=25, alpha=0.7, label=split, color=split_colors[split])
        axes[2].scatter(
            g["duration_s"] / 60, g["path_km"], s=18, label=split, color=split_colors[split]
        )
    axes[0].set(title="GPS fixes per trip", xlabel="fixes", ylabel="trips")
    axes[1].set(title="Road arcs per trip network", xlabel="thousand arcs", ylabel="trips")
    axes[2].set(title="Trip duration vs GPS path length", xlabel="minutes", ylabel="km")
    for ax in axes:
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "trip_sizes.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    dt = obs["dt_prev"].dropna()
    axes[0].hist(np.clip(dt, 0, 10), bins=np.arange(0, 10.25, 0.25), color="#2563eb")
    axes[0].set_yscale("log")
    axes[0].set(title="Sampling interval (clipped at 10 s)", xlabel="seconds", ylabel="count (log)")
    sp = obs["speed_prev"].dropna()
    axes[1].hist(np.clip(sp, 0, 60), bins=60, color="#2563eb")
    axes[1].set(
        title="Speed between consecutive fixes (clipped at 60 m/s)", xlabel="m/s", ylabel="count"
    )
    fig.tight_layout()
    fig.savefig(out / "sampling_and_speed.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(np.clip(obs["residual_m"], 0, 100), bins=100, color="#16a34a")
    axes[0].axvline(30, color="#dc2626", ls="--", label="30 m")
    axes[0].set_yscale("log")
    axes[0].set(
        title="Distance from fix to its aligned reference arc",
        xlabel="metres (clipped at 100)",
        ylabel="fixes (log)",
    )
    axes[0].legend()
    ordered = trips.sort_values("align_far_frac", ascending=False)
    axes[1].bar(
        range(len(ordered)),
        ordered["align_far_frac"] * 100,
        color=[split_colors[s] for s in ordered["split"]],
    )
    axes[1].set(
        title="Share of fixes > 30 m from reference arc, per trip",
        xlabel="trips (sorted)",
        ylabel="%",
    )
    fig.tight_layout()
    fig.savefig(out / "reference_alignment.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for split, g in trips.groupby("split"):
        axes[0].scatter(
            (g["lon_min"] + g["lon_max"]) / 2,
            (g["lat_min"] + g["lat_max"]) / 2,
            s=25,
            color=split_colors[split],
            label=split,
        )
    axes[0].set(title="Trip centroids (lon, lat)", xlabel="longitude", ylabel="latitude")
    axes[0].legend()
    axes[1].scatter(
        trips["largest_weak_frac"] * 100, trips["weak_components"], s=18, color="#6b7280"
    )
    axes[1].set(
        title="Network connectivity per trip",
        xlabel="largest weak component (% of nodes)",
        ylabel="weak components",
    )
    fig.tight_layout()
    fig.savefig(out / "geography_and_connectivity.png", dpi=150)
    plt.close(fig)


def _trajectory_panel(directory: Path, trip_ids: list[str], cfg: Config, out: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, tid in zip(axes.ravel(), trip_ids, strict=False):
        ctx = TripContext.load(directory, tid, cfg)
        net = ctx.network
        pad = 300
        box = (
            (net.node_x >= ctx.x.min() - pad)
            & (net.node_x <= ctx.x.max() + pad)
            & (net.node_y >= ctx.y.min() - pad)
            & (net.node_y <= ctx.y.max() + pad)
        )
        arcs = np.flatnonzero(box[net.arc_from] & box[net.arc_to])
        xs = np.column_stack(
            [
                net.node_x[net.arc_from[arcs]],
                net.node_x[net.arc_to[arcs]],
                np.full(arcs.size, np.nan),
            ]
        ).ravel()
        ys = np.column_stack(
            [
                net.node_y[net.arc_from[arcs]],
                net.node_y[net.arc_to[arcs]],
                np.full(arcs.size, np.nan),
            ]
        ).ravel()
        ax.plot(xs, ys, color="#d1d5db", lw=0.5)
        ax.scatter(ctx.x, ctx.y, s=1.5, c=ctx.t - ctx.t[0], cmap="viridis")
        ax.set_title(f"trip {tid} ({ctx.trip.n_obs} fixes, EPSG:{ctx.projector.epsg})", fontsize=10)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Projected GPS tracks over their road networks (colour = time)")
    fig.tight_layout()
    fig.savefig(out / "trajectories.png", dpi=150)
    plt.close(fig)


def run(cfg: Config) -> None:
    out = cfg.results_dir / "eda"
    out.mkdir(parents=True, exist_ok=True)
    with run_stage("eda", cfg) as rec:
        rows, obs_parts = [], []
        for split in ("train", "student_test"):
            directory = cfg.split_dir(split)
            ids = discover_trips(directory)
            res = Parallel(n_jobs=-1)(delayed(profile_trip)(directory, tid, cfg) for tid in ids)
            for row, obs in res:
                row["split"] = split
                obs["split"] = split
                rows.append(row)
                obs_parts.append(obs)
        trips = pd.DataFrame(rows)
        obs = pd.concat(obs_parts, ignore_index=True)
        trips.to_csv(out / "trips.csv", index=False)

        summary: dict[str, object] = {}
        for split, g in trips.groupby("split"):
            o = obs[obs["split"] == split]
            summary[split] = {
                "trips": len(g),
                "fixes": int(g["n_obs"].sum()),
                "fixes_per_trip_min": int(g["n_obs"].min()),
                "fixes_per_trip_median": float(g["n_obs"].median()),
                "fixes_per_trip_max": int(g["n_obs"].max()),
                "raw_rows": int(g["clean_raw_rows"].sum()),
                "non_finite_rows": int(g["clean_non_finite"].sum()),
                "out_of_range_rows": int(g["clean_out_of_range"].sum()),
                "duplicate_timestamps": int(g["clean_duplicate_timestamps"].sum()),
                "trips_reordered": int(g["clean_reordered"].sum()),
                "dt_exact_1s_frac": float(np.isclose(o["dt_prev"].dropna(), 1.0).mean()),
                "gaps_over_5s": int(g["gaps_over_5s"].sum()),
                "gaps_over_30s": int(g["gaps_over_30s"].sum()),
                "trips_with_gap_over_30s": int((g["gaps_over_30s"] > 0).sum()),
                "epsg_codes": sorted(int(e) for e in g["epsg"].unique()),
                "nodes_median": float(g["n_nodes"].median()),
                "arcs_median": float(g["n_arcs"].median()),
                "twin_frac_median": float(g["twin_frac"].median()),
                "isolated_nodes_total": int(g["isolated_nodes"].sum()),
                "weak_components_median": float(g["weak_components"].median()),
                "largest_weak_frac_median": float(g["largest_weak_frac"].median()),
                "route_breaks_total": int(g["route_breaks"].sum()),
                "trips_with_route_breaks": int((g["route_breaks"] > 0).sum()),
                "align_resid_median_m": float(o["residual_m"].median()),
                "align_resid_p95_m": float(o["residual_m"].quantile(0.95)),
                "align_far_frac": float((o["residual_m"] > cfg.reference.far_threshold_m).mean()),
                "align_nearest_agree": float(o["nearest_agree"].mean()),
                "align_nearest_street_agree": float(o["nearest_street_agree"].mean()),
                "trips_far_frac_over_5pct": int((g["align_far_frac"] > 0.05).sum()),
                "track_in_node_bbox_frac_min": float(g["track_in_node_bbox_frac"].min()),
            }
        (out / "summary.json").write_text(json.dumps(summary, indent=2), "utf-8")
        anomalies = trips[
            (trips["align_far_frac"] > 0.05)
            | (trips["gaps_over_30s"] > 0)
            | (trips["jumps_over_70mps"] > 0)
            | (trips["route_breaks"] > 0)
        ][
            [
                "split",
                "trip_id",
                "n_obs",
                "align_far_frac",
                "route_breaks",
                "gaps_over_30s",
                "dt_max_s",
                "jumps_over_70mps",
                "speed_max_mps",
            ]
        ]
        anomalies.to_csv(out / "anomalous_trips.csv", index=False)

        _figures(trips, obs, out)
        train = trips[trips["split"] == "train"].sort_values("n_obs")
        picks = train["trip_id"].iloc[np.linspace(0, len(train) - 1, 6).astype(int)].tolist()
        _trajectory_panel(cfg.train_dir, picks, cfg, out)
        _eda_maps(cfg, trips, out)
        rec.extra["summary"] = summary
        log.info("EDA summary: %s", json.dumps(summary)[:2000])


def _eda_maps(cfg: Config, trips: pd.DataFrame, out: Path) -> None:
    """Folium maps of GPS + network + reference route for two training trips."""
    train = trips[trips["split"] == "train"]
    clean = train.sort_values("align_far_frac").iloc[len(train) // 2]["trip_id"]
    worst = train.sort_values("align_far_frac").iloc[-1]["trip_id"]
    for tid, label in ((clean, "typical"), (worst, "worst_reference")):
        ctx = TripContext.load(cfg.train_dir, tid, cfg)
        route = load_route(cfg.train_dir, tid, ctx.network.n_arcs)
        spec = MapSpec(
            title=f"Trip {tid} (train): GPS vs reference route",
            line_layers=[
                Layer("Reference route (.route)", COLORS["reference"], route.tolist(), weight=6)
            ],
        )
        html = save_map(build_map(ctx, spec), out / "maps" / f"eda_{label}_{tid}.html")
        try:
            screenshot(html, html.with_suffix(".png"))
        except Exception as exc:  # screenshots are a convenience, the HTML is the artifact
            log.warning("map screenshot failed for %s: %s", html.name, exc)
