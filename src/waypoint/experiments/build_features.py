"""Build and cache labelled candidate tables for train and student_test."""

from __future__ import annotations

import json

import numpy as np

from waypoint.config import Config
from waypoint.dataset import build_split
from waypoint.runlog import run_stage


def run(cfg: Config) -> None:
    with run_stage("features", cfg) as rec:
        summary = {}
        for split in ("train", "student_test"):
            table, fixes = build_split(cfg, split)
            scored = fixes[fixes["reliable"]]
            usable = fixes[fixes["trip_usable"]]
            rows = table[table["reliable"]]
            summary[split] = {
                "trips": int(fixes["trip_id"].nunique()),
                "trips_usable": int(fixes.loc[fixes["trip_usable"], "trip_id"].nunique()),
                "fixes": len(fixes),
                "fixes_reliable": len(scored),
                "candidate_rows": len(table),
                "candidate_rows_reliable": len(rows),
                "positive_rate_reliable": float(rows["label"].mean()),
                "mean_candidates_per_fix": float(fixes["n_candidates"].mean()),
                "fixes_without_candidates": int((fixes["n_candidates"] == 0).sum()),
                "miss_rate_usable_trips": float(1 - usable["ref_in_candidates"].mean()),
                "miss_rate_reliable_fixes": float(1 - scored["ref_in_candidates"].mean()),
                "feature_nan_cells": int(np.isnan(table.select_dtypes("float32").to_numpy()).sum()),
            }
        out = cfg.results_dir / "features"
        out.mkdir(parents=True, exist_ok=True)
        (out / "dataset_summary.json").write_text(json.dumps(summary, indent=2), "utf-8")
        rec.extra["summary"] = summary
