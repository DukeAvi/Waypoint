"""Typed configuration loaded from YAML, with a few environment overrides."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PathsConfig(_Strict):
    data_root: Path
    train_split: str = "train"
    dev_split: str = "student_test"
    results: Path = Path("results")
    artifacts: Path = Path("artifacts")


class CRSConfig(_Strict):
    epsg: Literal["auto"] | int = "auto"


class LoadingConfig(_Strict):
    lon_range: tuple[float, float] = (-180.0, 180.0)
    lat_range: tuple[float, float] = (-80.0, 84.0)


class CandidateConfig(_Strict):
    radius_m: float = Field(gt=0)
    k_nearest: int = Field(ge=1)
    densify_step_m: float = Field(gt=0)
    fallback_search_m: float = Field(gt=0)
    study_radii_m: list[float]
    study_k: list[int]


class ReferenceConfig(_Strict):
    far_threshold_m: float = 30.0
    max_trip_far_frac: float = 0.25


class FeatureConfig(_Strict):
    heading_min_displacement_m: float = 4.0
    heading_max_window: int = 5
    context_window: int = 3
    density_radius_m: float = 20.0
    groups: list[str]


class CVConfig(_Strict):
    n_splits: int = 5
    seeds: list[int]
    bootstrap_resamples: int = 2000


class ComparisonConfig(_Strict):
    knn_max_train_rows: int = 300_000
    models: list[str]


class SelectionConfig(_Strict):
    model: str


class TuningConfig(_Strict):
    n_trials: int = 60
    timeout_s: int = 7200
    parallel_trials: int = 1
    threads_per_trial: int = -1


class HMMConfig(_Strict):
    emission_weight: float = 1.0
    distance_weight: float = 0.0
    sigma_m: float = 10.0
    beta_m: float = 5.0
    disconnected_log_penalty: float = -25.0
    gap_reset_s: float = 60.0
    max_route_factor: float = 3.0
    route_slack_m: float = 60.0
    max_route_m: float = 3000.0
    backtrack_tolerance_m: float = 10.0
    min_prob: float = 1e-6
    decoder_trials: int = 50


class ContinuityConfig(_Strict):
    max_speed_mps: float = 50.0
    slack_m: float = 50.0


class APIConfig(_Strict):
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: list[str] = ["*"]
    serve_dir: Path | None = None
    network_context_m: float = 120.0
    log_file: Path = Path("results/api_runs/server.log")


class Config(_Strict):
    seed: int
    paths: PathsConfig
    crs: CRSConfig
    loading: LoadingConfig
    candidates: CandidateConfig
    reference: ReferenceConfig
    features: FeatureConfig
    cv: CVConfig
    comparison: ComparisonConfig
    selection: SelectionConfig
    tuning: TuningConfig
    hmm: HMMConfig
    continuity: ContinuityConfig
    api: APIConfig

    def resolve(self, path: Path) -> Path:
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    @property
    def data_root(self) -> Path:
        return self.resolve(self.paths.data_root)

    @property
    def train_dir(self) -> Path:
        return self.data_root / self.paths.train_split

    @property
    def dev_dir(self) -> Path:
        return self.data_root / self.paths.dev_split

    @property
    def results_dir(self) -> Path:
        return self.resolve(self.paths.results)

    @property
    def artifacts_dir(self) -> Path:
        return self.resolve(self.paths.artifacts)

    @property
    def serve_dir(self) -> Path:
        return self.resolve(self.api.serve_dir) if self.api.serve_dir else self.dev_dir

    def split_dir(self, split: str) -> Path:
        if split == "train":
            return self.train_dir
        if split == "student_test":
            return self.dev_dir
        return self.resolve(Path(split))


def load_config(path: str | Path | None = None) -> Config:
    """Load the YAML config, then apply environment overrides."""
    cfg_path = Path(path or os.environ.get("WAYPOINT_CONFIG") or DEFAULT_CONFIG)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Config {cfg_path} must be a YAML mapping")

    env_map = {
        "WAYPOINT_DATA_ROOT": ("paths", "data_root"),
        "WAYPOINT_SERVE_DIR": ("api", "serve_dir"),
        "WAYPOINT_API_HOST": ("api", "host"),
        "WAYPOINT_API_PORT": ("api", "port"),
    }
    for env, (section, key) in env_map.items():
        value = os.environ.get(env)
        if value:
            raw.setdefault(section, {})[key] = value
    return Config.model_validate(raw)
