"""Run manifests: every stage records seed, config, git state, command and time."""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from waypoint.config import PROJECT_ROOT, Config

log = logging.getLogger(__name__)


def setup_logging(level: str = "INFO", log_file: Path | None = None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )


def git_state() -> dict[str, Any]:
    def _run(*args: str) -> str:
        try:
            out = subprocess.run(
                ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10
            )
            return out.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    commit = _run("rev-parse", "HEAD") or "unknown"
    dirty = bool(_run("status", "--porcelain", "--", "."))
    return {"commit": commit, "dirty": dirty}


def config_hash(cfg: Config) -> str:
    blob = json.dumps(cfg.model_dump(mode="json"), sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


@dataclass
class RunRecord:
    stage: str
    cfg: Config
    extra: dict[str, Any] = field(default_factory=dict)
    started: float = field(default_factory=time.time)

    def manifest(self, status: str) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "status": status,
            "started_utc": datetime.fromtimestamp(self.started, UTC).isoformat(),
            "finished_utc": datetime.now(UTC).isoformat(),
            "duration_s": round(time.time() - self.started, 3),
            "seed": self.cfg.seed,
            "config_hash": config_hash(self.cfg),
            "config": self.cfg.model_dump(mode="json"),
            "git": git_state(),
            "command": " ".join(sys.argv),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            **self.extra,
        }


@contextmanager
def run_stage(stage: str, cfg: Config, **extra: Any) -> Iterator[RunRecord]:
    """Log a stage and write results/logs/<timestamp>_<stage>.json when it ends."""
    record = RunRecord(stage=stage, cfg=cfg, extra=dict(extra))
    logs_dir = cfg.results_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.fromtimestamp(record.started, UTC).strftime("%Y%m%dT%H%M%SZ")
    path = logs_dir / f"{stamp}_{stage}.json"
    log.info("stage %s started (config %s)", stage, config_hash(cfg))
    status = "failed"
    try:
        yield record
        status = "ok"
    finally:
        path.write_text(json.dumps(record.manifest(status), indent=2, default=str), "utf-8")
        log.info("stage %s %s in %.1fs -> %s", stage, status, time.time() - record.started, path)
