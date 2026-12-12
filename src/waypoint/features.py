"""Features for each (GPS fix, candidate arc) pair.

Everything here is label-free: inputs are the projected track, timestamps,
the road network and the candidate table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from waypoint.config import FeatureConfig
from waypoint.context import TripContext
from waypoint.geo import angle_diff_deg, bearing_deg, point_segment

FEATURE_GROUPS: dict[str, list[str]] = {
    "geometry": [
        "dist_m",
        "dist_rank",
        "dist_gap_m",
        "offset_frac",
        "arc_length_m",
        "dist_to_endpoint_m",
    ],
    "heading": ["bearing_diff_deg", "heading_valid", "along_speed_mps", "turn_deg"],
    "motion": ["speed_mps", "dt_prev_s", "dt_next_s"],
    "context": ["prev_dist_m", "next_dist_m", "window_mean_dist_m"],
    "topology": ["n_candidates", "n_dense", "from_in_degree", "to_out_degree", "is_two_way"],
}

ALL_FEATURES: list[str] = [f for group in FEATURE_GROUPS.values() for f in group]


def features_for_groups(groups: list[str]) -> list[str]:
    unknown = set(groups) - set(FEATURE_GROUPS)
    if unknown:
        raise ValueError(f"Unknown feature groups: {sorted(unknown)}")
    return [f for g in FEATURE_GROUPS for f in FEATURE_GROUPS[g] if g in groups]


def fix_kinematics(x: np.ndarray, y: np.ndarray, t: np.ndarray, cfg: FeatureConfig) -> pd.DataFrame:
    """Per-fix motion quantities from neighbouring fixes."""
    n = x.size
    idx = np.arange(n)
    dt = np.diff(t)
    dt_prev = np.r_[np.nan, dt]
    dt_next = np.r_[dt, np.nan]
    dt_prev[0] = dt_next[0]
    dt_next[-1] = dt_prev[-1]

    lo, hi = np.maximum(idx - 1, 0), np.minimum(idx + 1, n - 1)
    span = t[hi] - t[lo]
    disp = np.hypot(x[hi] - x[lo], y[hi] - y[lo])
    speed = np.divide(disp, span, out=np.zeros(n), where=span > 0)

    # Heading from the narrowest symmetric window with enough displacement.
    heading = np.full(n, np.nan)
    for w in range(1, cfg.heading_max_window + 1):
        lo, hi = np.maximum(idx - w, 0), np.minimum(idx + w, n - 1)
        dx, dy = x[hi] - x[lo], y[hi] - y[lo]
        ok = np.isnan(heading) & (np.hypot(dx, dy) >= cfg.heading_min_displacement_m)
        heading[ok] = bearing_deg(dx[ok], dy[ok])

    # Turning: bearing into the fix vs bearing out of it.
    w = 2
    lo, hi = np.maximum(idx - w, 0), np.minimum(idx + w, n - 1)
    bdx, bdy = x - x[lo], y - y[lo]
    fdx, fdy = x[hi] - x, y[hi] - y
    ok = (np.hypot(bdx, bdy) >= cfg.heading_min_displacement_m) & (
        np.hypot(fdx, fdy) >= cfg.heading_min_displacement_m
    )
    turn = np.zeros(n)
    turn[ok] = angle_diff_deg(bearing_deg(bdx[ok], bdy[ok]), bearing_deg(fdx[ok], fdy[ok]))

    return pd.DataFrame(
        {
            "dt_prev_s": dt_prev,
            "dt_next_s": dt_next,
            "speed_mps": speed,
            "heading": heading,
            "turn_deg": turn,
        }
    )


def compute_features(ctx: TripContext, cands: pd.DataFrame, cfg: FeatureConfig) -> pd.DataFrame:
    """Feature table aligned row-for-row with ``cands`` (columns obs, arc, dist, t)."""
    net = ctx.network
    x, y, t = ctx.x, ctx.y, ctx.t
    n = x.size
    obs = cands["obs"].to_numpy()
    arc = cands["arc"].to_numpy()
    dist = cands["dist"].to_numpy()
    frac = cands["t"].to_numpy()

    kin = fix_kinematics(x, y, t, cfg)
    out = pd.DataFrame(index=cands.index)
    out["dist_m"] = dist
    grp = pd.Series(dist).groupby(obs)
    out["dist_rank"] = grp.rank(method="min").to_numpy() - 1
    out["dist_gap_m"] = dist - grp.transform("min").to_numpy()
    out["offset_frac"] = frac
    length = net.arc_len[arc]
    out["arc_length_m"] = length
    out["dist_to_endpoint_m"] = np.minimum(frac, 1 - frac) * length

    heading = kin["heading"].to_numpy()[obs]
    valid = ~np.isnan(heading)
    out["bearing_diff_deg"] = np.where(
        valid, angle_diff_deg(net.arc_bearing[arc], np.nan_to_num(heading)), 90.0
    )
    out["heading_valid"] = valid.astype(np.float64)

    ax, ay = net.node_x[net.arc_from[arc]], net.node_y[net.arc_from[arc]]
    bx, by = net.node_x[net.arc_to[arc]], net.node_y[net.arc_to[arc]]
    safe_len = np.where(length > 0, length, 1.0)
    ux, uy = (bx - ax) / safe_len, (by - ay) / safe_len
    lo, hi = np.maximum(obs - 1, 0), np.minimum(obs + 1, n - 1)
    span = t[hi] - t[lo]
    along = (x[hi] - x[lo]) * ux + (y[hi] - y[lo]) * uy
    out["along_speed_mps"] = np.divide(along, span, out=np.zeros(obs.size), where=span > 0)
    out["turn_deg"] = kin["turn_deg"].to_numpy()[obs]

    out["speed_mps"] = kin["speed_mps"].to_numpy()[obs]
    out["dt_prev_s"] = kin["dt_prev_s"].to_numpy()[obs]
    out["dt_next_s"] = kin["dt_next_s"].to_numpy()[obs]

    def dist_at(offset: int) -> np.ndarray:
        j = np.clip(obs + offset, 0, n - 1)
        d, _, _ = point_segment(x[j], y[j], ax, ay, bx, by)
        return d

    out["prev_dist_m"] = dist_at(-1)
    out["next_dist_m"] = dist_at(1)
    w = cfg.context_window
    out["window_mean_dist_m"] = np.mean([dist_at(k) for k in range(-w, w + 1)], axis=0)

    out["n_candidates"] = np.bincount(obs, minlength=n)[obs].astype(np.float64)
    dense = np.bincount(obs[dist <= cfg.density_radius_m], minlength=n)
    out["n_dense"] = dense[obs].astype(np.float64)
    out["from_in_degree"] = net.in_degree[net.arc_from[arc]].astype(np.float64)
    out["to_out_degree"] = net.out_degree[net.arc_to[arc]].astype(np.float64)
    out["is_two_way"] = (net.twin[arc] >= 0).astype(np.float64)

    assert list(out.columns) == ALL_FEATURES, "feature order drifted from FEATURE_GROUPS"
    return out
