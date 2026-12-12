"""Request and response models of the Waypoint API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ErrorBody(BaseModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    error: ErrorBody


class HealthResponse(BaseModel):
    status: str
    model: str
    trips_loaded: int
    serve_dir: str
    uptime_s: float
    version: str


class TripSummary(BaseModel):
    trip_id: str
    fixes: int
    duration_s: float
    network_arcs: int
    center: tuple[float, float] = Field(description="[lat, lon] of the track centroid")


class TripsResponse(BaseModel):
    trips: list[TripSummary]


class PredictRequest(BaseModel):
    trip_id: str = Field(
        min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_\-]+$", examples=["00000000"]
    )


class Metrics(BaseModel):
    reference_available: bool
    pointwise_accuracy: float | None = None
    classifier_only_accuracy: float | None = None
    pointwise_accuracy_all_fixes: float | None = None
    scored_fixes: int | None = None
    total_fixes: int | None = None
    reference_far_fraction: float | None = None
    route_continuity: float | None = None
    classifier_only_continuity: float | None = None
    route_f1: float | None = None
    route_precision: float | None = None
    route_recall: float | None = None
    route_edit_similarity: float | None = None
    unmatched_fixes: int
    note: str | None = None


class PredictResponse(BaseModel):
    trip_id: str
    model: dict[str, Any]
    fixes: int
    candidates: int
    predicted_arcs: list[int] = Field(description="Viterbi arc id per GPS fix, -1 = unmatched")
    decoder_events: dict[str, int]
    metrics: Metrics
    timings_ms: dict[str, float]
    gps: dict[str, Any] = Field(description="GeoJSON LineString of the GPS track")
    route: dict[str, Any] = Field(
        description="GeoJSON FeatureCollection of the reconstructed route"
    )
    network: dict[str, Any] = Field(description="GeoJSON MultiLineString of nearby road arcs")
