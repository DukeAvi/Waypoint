"""Zoomed map for the README: where Viterbi corrects the classifier.

Trip choice: among student_test trips where the decoder reaches at least 85%,
the one with the most fixes the classifier got wrong and Viterbi got right.
The map shows only the 90-fix window with the most such corrections.

Reads results/decoding/student_test_fixes_tuned.parquet (written by the decode
stage) and writes results/decoding/maps/readme_<trip>.{html,png}.

Usage: python scripts/readme_map.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from waypoint.config import load_config
from waypoint.context import TripContext
from waypoint.viz.maps import COLORS, Layer, MapSpec, PointLayer, build_map, save_map, screenshot

WINDOW = 90
MIN_HMM_ACC = 0.85
PAD = 0.15


def connect(arcs: np.ndarray, ctx: TripContext, bound: float = 2000.0) -> list[int]:
    """Per-fix arcs joined by shortest paths; -1 breaks the line where no path exists."""
    net, out, prev = ctx.network, [], -1
    for a in arcs:
        a = int(a)
        if a < 0 or a == prev:
            continue
        if prev >= 0:
            gap = ctx.paths.path_arcs(int(net.arc_to[prev]), int(net.arc_from[a]), bound)
            out.extend([-1] if gap is None else gap)
        out.append(a)
        prev = a
    return out


def main() -> None:
    cfg = load_config()
    out = cfg.results_dir / "decoding"
    fixes = pd.read_parquet(out / "student_test_fixes_tuned.parquet")
    r = fixes[fixes["reliable"]]
    clf_ok, hmm_ok = r["clf_arc"] == r["ref_arc"], r["hmm_arc"] == r["ref_arc"]
    per_trip = pd.DataFrame(
        {
            "clf_acc": clf_ok.groupby(r["trip_id"]).mean(),
            "hmm_acc": hmm_ok.groupby(r["trip_id"]).mean(),
            "corrected": (~clf_ok & hmm_ok).groupby(r["trip_id"]).sum(),
        }
    )
    tid = per_trip[per_trip["hmm_acc"] >= MIN_HMM_ACC]["corrected"].idxmax()
    row = per_trip.loc[tid]

    f = fixes[fixes["trip_id"] == tid].sort_values("obs").reset_index(drop=True)
    rel = f["reliable"].to_numpy()
    ref, clf, hmm = (f[c].to_numpy() for c in ("ref_arc", "clf_arc", "hmm_arc"))
    corrected = rel & (clf != ref) & (hmm == ref)
    still_wrong = rel & (hmm != ref)
    counts = np.convolve(corrected.astype(int), np.ones(WINDOW, dtype=int), mode="valid")
    start = int(counts.argmax())
    win = slice(start, start + WINDOW)

    ctx = TripContext.load(cfg.dev_dir, tid, cfg)
    obs = f["obs"].to_numpy()[win]
    lat, lon = ctx.trip.lat[obs], ctx.trip.lon[obs]
    dlat, dlon = PAD * (lat.max() - lat.min()), PAD * (lon.max() - lon.min())
    bounds = ((lat.min() - dlat, lon.min() - dlon), (lat.max() + dlat, lon.max() + dlon))

    spec = MapSpec(
        title=(
            f"Trip {tid} (student_test): classifier {row['clf_acc']:.1%}, "
            f"Viterbi {row['hmm_acc']:.1%}"
        ),
        bounds=bounds,
        gps_index=obs,
        collapse_controls=True,
        line_layers=[
            Layer(
                "Reference route (.route)",
                COLORS["reference"],
                connect(ref[win], ctx),
                weight=10,
                opacity=0.45,
            ),
            Layer(
                "Classifier-only picks",
                COLORS["classifier"],
                [int(a) for a in clf[win]],
                weight=3,
                dash="2 7",
            ),
            Layer("Viterbi route", COLORS["predicted"], connect(hmm[win], ctx), weight=3.5),
        ],
        point_layers=[
            PointLayer(
                "Classifier wrong, Viterbi right",
                COLORS["classifier"],
                obs[corrected[win]],
                radius=4,
            ),
            PointLayer("Viterbi still wrong", COLORS["error"], obs[still_wrong[win]], radius=4),
        ],
    )
    html = save_map(build_map(ctx, spec), out / "maps" / f"readme_{tid}.html")
    screenshot(html, html.with_suffix(".png"))
    summary = {
        "trip_id": tid,
        "clf_acc": float(row["clf_acc"]),
        "hmm_acc": float(row["hmm_acc"]),
        "corrected_in_trip": int(row["corrected"]),
        "window_fixes": [int(start), int(start + WINDOW)],
        "corrected_in_window": int(counts[start]),
        "still_wrong_in_window": int(still_wrong[win].sum()),
    }
    (out / "maps" / "readme_map.json").write_text(json.dumps(summary, indent=2), "utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
