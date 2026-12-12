"""FastAPI application: GET /health, GET /trips, POST /predict.

Run with ``python -m waypoint.api`` (host and port from config or
WAYPOINT_API_HOST / WAYPOINT_API_PORT).
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from waypoint import __version__
from waypoint.api.schemas import (
    ErrorResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
    TripsResponse,
)
from waypoint.api.service import TripNotFound, WaypointService
from waypoint.config import PROJECT_ROOT, Config, load_config

request_log = logging.getLogger("waypoint.requests")


def _error(status: int, code: str, message: str, **details: object) -> JSONResponse:
    body = ErrorResponse.model_validate(
        {"error": {"code": code, "message": message, "details": details}}
    )
    return JSONResponse(status_code=status, content=body.model_dump())


def _setup_request_log(path: Path) -> None:
    """JSON request lines to the console and to a log file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for h in list(request_log.handlers):
        request_log.removeHandler(h)
        h.close()
    for handler in (logging.FileHandler(path, encoding="utf-8"), logging.StreamHandler()):
        handler.setFormatter(logging.Formatter("%(message)s"))
        request_log.addHandler(handler)
    request_log.setLevel(logging.INFO)
    request_log.propagate = False


def create_app(cfg: Config | None = None, service: WaypointService | None = None) -> FastAPI:
    cfg = cfg or load_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        _setup_request_log(cfg.resolve(cfg.api.log_file))
        app.state.service = service or WaypointService(cfg)
        yield

    app = FastAPI(title="Waypoint map-matching API", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.api.cors_origins,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def log_requests(request: Request, call_next):  # type: ignore[no-untyped-def]
        rid = uuid.uuid4().hex[:12]
        request.state.request_id = rid
        request.state.trip_id = None
        t0 = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = rid
            return response
        finally:
            entry = {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "request_id": rid,
                "client": request.client.host if request.client else None,
                "method": request.method,
                "path": request.url.path,
                "status": status,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "trip_id": getattr(request.state, "trip_id", None),
                "accuracy": getattr(request.state, "accuracy", None),
            }
            request_log.info(json.dumps(entry))

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return _error(
            422,
            "INVALID_REQUEST",
            "Request body failed validation",
            errors=json.loads(json.dumps(exc.errors(), default=str)),
        )

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
        return _error(exc.status_code, "HTTP_ERROR", str(exc.detail))

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        svc: WaypointService = request.app.state.service
        return HealthResponse(
            status="ok",
            model=str(svc.model.meta.get("model")),
            trips_loaded=len(svc.trips),
            serve_dir=svc.serve_dir.name,
            uptime_s=round(time.time() - svc.started, 1),
            version=__version__,
        )

    @app.get("/trips", response_model=TripsResponse)
    def trips(request: Request) -> TripsResponse:
        return TripsResponse.model_validate({"trips": request.app.state.service.trip_summaries()})

    @app.post("/predict", response_model=PredictResponse, responses={404: {"model": ErrorResponse}})
    def predict(body: PredictRequest, request: Request) -> PredictResponse | JSONResponse:
        svc: WaypointService = request.app.state.service
        request.state.trip_id = body.trip_id
        try:
            result = svc.predict(body.trip_id)
        except TripNotFound:
            return _error(
                404,
                "TRIP_NOT_FOUND",
                f"Trip {body.trip_id!r} is not in the server's data directory",
                available=sorted(svc.trips),
            )
        except Exception as exc:  # report, do not leak a stack trace to the client
            logging.getLogger("waypoint.api").exception("prediction failed for %s", body.trip_id)
            return _error(500, "PREDICTION_FAILED", f"Prediction failed: {type(exc).__name__}")
        request.state.accuracy = result["metrics"].get("pointwise_accuracy")
        return PredictResponse.model_validate(result)

    ui_dir = PROJECT_ROOT / "ui"
    if ui_dir.is_dir():
        app.mount("/ui", StaticFiles(directory=ui_dir, html=True), name="ui")
    return app


def main() -> None:
    import uvicorn

    from waypoint.runlog import setup_logging

    cfg = load_config()
    setup_logging("INFO")
    logging.getLogger("waypoint.api").info(
        "serving trips from %s on http://%s:%s (UI at /ui/)",
        cfg.serve_dir,
        cfg.api.host,
        cfg.api.port,
    )
    uvicorn.run(create_app(cfg), host=cfg.api.host, port=int(cfg.api.port), log_level="warning")


if __name__ == "__main__":
    main()
