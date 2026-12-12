"""Break down the decoder's remaining errors on student_test.

For every scored fix the tuned Viterbi decoder got wrong, records the error type
(opposite-direction twin of the reference arc, an arc sharing a node with it, or
another road) and how far the vehicle moved in the 6 s around the fix. Writes
results/decoding/error_analysis.csv (per trip) and error_analysis.json (totals).

Usage: python scripts/error_analysis.py
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from waypoint.config import load_config  # noqa: E402
from waypoint.context import TripContext  # noqa: E402
from waypoint.geo import angle_diff_deg  # noqa: E402
from waypoint.runlog import run_stage, setup_logging  # noqa: E402

log = logging.getLogger("error_analysis")

WINDOW = 3  # fixes either side for the movement estimate
SLOW_M = 10.0  # displacement over the window below which direction is ambiguous


def main() -> None:
    setup_logging()
    cfg = load_config()
    out = cfg.results_dir / "decoding"
    with run_stage("error_analysis", cfg, window=WINDOW, slow_m=SLOW_M) as rec:
        fixes = pd.read_parquet(out / "student_test_fixes_tuned.parquet")
        rows = []
        for tid, g in fixes.groupby("trip_id", sort=True):
            ctx = TripContext.load(cfg.dev_dir, str(tid), cfg)
            net = ctx.network
            g = g.sort_values("obs")
            obs = g["obs"].to_numpy()
            x, y = ctx.x[obs], ctx.y[obs]
            i = np.arange(len(obs))
            lo, hi = np.maximum(i - WINDOW, 0), np.minimum(i + WINDOW, len(obs) - 1)
            disp = np.hypot(x[hi] - x[lo], y[hi] - y[lo])
            heading = np.degrees(np.arctan2(x[hi] - x[lo], y[hi] - y[lo])) % 360
            ref, pred = g["ref_arc"].to_numpy(), g["hmm_arc"].to_numpy()
            wrong = g["reliable"].to_numpy() & (pred != ref) & (pred >= 0)
            reverse = wrong & (net.twin[ref] == pred)
            touching = (
                (net.arc_from[pred] == net.arc_from[ref])
                | (net.arc_from[pred] == net.arc_to[ref])
                | (net.arc_to[pred] == net.arc_from[ref])
                | (net.arc_to[pred] == net.arc_to[ref])
            )
            adjacent = wrong & ~reverse & touching
            moving_rev = reverse & (disp >= SLOW_M)
            pred_better = angle_diff_deg(
                heading[moving_rev], net.arc_bearing[pred[moving_rev]]
            ) < angle_diff_deg(heading[moving_rev], net.arc_bearing[ref[moving_rev]])
            rows.append(
                {
                    "trip_id": str(tid).zfill(8),
                    "errors": int(wrong.sum()),
                    "reverse": int(reverse.sum()),
                    "reverse_slow": int((reverse & (disp < SLOW_M)).sum()),
                    "reverse_moving": int(moving_rev.sum()),
                    "reverse_moving_pred_heading_closer": int(pred_better.sum()),
                    "adjacent": int(adjacent.sum()),
                    "other": int((wrong & ~reverse & ~adjacent).sum()),
                    "errors_slow": int((wrong & (disp < SLOW_M)).sum()),
                    "scored_slow": int((g["reliable"].to_numpy() & (disp < SLOW_M)).sum()),
                    "scored": int(g["reliable"].sum()),
                }
            )
        df = pd.DataFrame(rows)
        df.to_csv(out / "error_analysis.csv", index=False)
        tot = df.drop(columns="trip_id").sum()
        summary = {
            **{k: int(v) for k, v in tot.items()},
            "error_rate_slow": float(tot["errors_slow"] / tot["scored_slow"]),
            "error_rate_moving": float(
                (tot["errors"] - tot["errors_slow"]) / (tot["scored"] - tot["scored_slow"])
            ),
            "window_fixes": WINDOW,
            "slow_threshold_m": SLOW_M,
        }
        (out / "error_analysis.json").write_text(json.dumps(summary, indent=2), "utf-8")
        rec.extra.update(summary=summary)
        log.info("error analysis: %s", summary)


if __name__ == "__main__":
    main()
