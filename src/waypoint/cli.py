"""Command line entry point: ``python -m waypoint <stage>``."""

from __future__ import annotations

import argparse
import importlib
import logging

from waypoint.config import load_config
from waypoint.runlog import setup_logging

STAGES = {
    "eda": "waypoint.experiments.eda",
    "candidates": "waypoint.experiments.candidate_study",
    "features": "waypoint.experiments.build_features",
    "ablation": "waypoint.experiments.ablation",
    "compare": "waypoint.experiments.compare",
    "tune": "waypoint.experiments.tune",
    "decode": "waypoint.experiments.decode",
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="waypoint", description=__doc__)
    parser.add_argument("stage", choices=[*STAGES, "all"])
    parser.add_argument("--config", default=None, help="YAML config (default configs/default.yaml)")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    setup_logging(args.log_level, cfg.results_dir / "logs" / "pipeline.log")
    stages = list(STAGES) if args.stage == "all" else [args.stage]
    for stage in stages:
        logging.getLogger("waypoint").info("running stage %s", stage)
        importlib.import_module(STAGES[stage]).run(cfg)


if __name__ == "__main__":
    main()
