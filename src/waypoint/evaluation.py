"""Server-side scoring of a prediction against the private reference route.

Runs after prediction is complete and returns aggregate numbers only. The
reference arcs themselves never leave this module.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from waypoint.config import Config
from waypoint.context import TripContext
from waypoint.inference import Prediction
from waypoint.metrics import continuity, route_metrics
from waypoint.reference import load_route, reference_labels

REFERENCE_NOTE = (
    "Accuracy is agreement with per-fix labels derived from the .route file by monotone "
    "geometric alignment. Scored fixes exclude those more than the configured distance "
    "from their aligned reference arc."
)


def score_trip(directory: Path, ctx: TripContext, pred: Prediction, cfg: Config) -> dict[str, Any]:
    cc = cfg.continuity
    out: dict[str, Any] = {
        "route_continuity": continuity(
            pred.pred_arc, ctx.t, ctx.network, ctx.paths, cc.max_speed_mps, cc.slack_m
        )[0],
        "classifier_only_continuity": continuity(
            pred.clf_arc, ctx.t, ctx.network, ctx.paths, cc.max_speed_mps, cc.slack_m
        )[0],
        "unmatched_fixes": int((pred.pred_arc < 0).sum()),
    }
    try:
        route = load_route(directory, ctx.trip_id, ctx.network.n_arcs)
    except FileNotFoundError:
        out.update(
            reference_available=False, note="No reference route on the server for this trip."
        )
        return out
    ref = reference_labels(
        ctx.x,
        ctx.y,
        ctx.network,
        route,
        cfg.reference.far_threshold_m,
        cfg.reference.max_trip_far_frac,
    )
    arcs, mask = ref.alignment.ref_arc, ref.alignment.residual_m <= cfg.reference.far_threshold_m
    recon = [a for seg in pred.decode.route_segments for a in seg]
    rm = route_metrics(recon, route)
    out.update(
        reference_available=True,
        pointwise_accuracy=float(np.mean(pred.pred_arc[mask] == arcs[mask]))
        if mask.any()
        else None,
        classifier_only_accuracy=float(np.mean(pred.clf_arc[mask] == arcs[mask]))
        if mask.any()
        else None,
        pointwise_accuracy_all_fixes=float(np.mean(pred.pred_arc == arcs)),
        scored_fixes=int(mask.sum()),
        total_fixes=int(arcs.size),
        reference_far_fraction=ref.far_frac,
        route_f1=rm["route_f1"],
        route_precision=rm["route_precision"],
        route_recall=rm["route_recall"],
        route_edit_similarity=rm["route_edit_similarity"],
        note=REFERENCE_NOTE,
    )
    return out
