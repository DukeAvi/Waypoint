"""API smoke tests and leakage guards on a tiny model trained on synthetic trips."""

from __future__ import annotations

import ast
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from waypoint.config import PROJECT_ROOT
from waypoint.context import TripContext
from waypoint.features import ALL_FEATURES
from waypoint.inference import TrainedModel, candidate_table, predict_trip
from waypoint.io import discover_trips
from waypoint.reference import load_route, reference_labels

INFERENCE_MODULES = [
    "inference.py",
    "hmm.py",
    "features.py",
    "candidates.py",
    "context.py",
    "io.py",
    "network.py",
    "geo.py",
    "api/service.py",
]


@pytest.fixture
def trained(cfg) -> TrainedModel:
    rows = []
    for trip_id in discover_trips(cfg.train_dir):
        ctx = TripContext.load(cfg.train_dir, trip_id, cfg)
        table = candidate_table(ctx, cfg)
        route = load_route(cfg.train_dir, trip_id, ctx.network.n_arcs)
        ref = reference_labels(ctx.x, ctx.y, ctx.network, route, 30.0, 0.25)
        table["label"] = (
            table["arc"].to_numpy() == ref.alignment.ref_arc[table["obs"].to_numpy()]
        ).astype(int)
        rows.append(table)
    data = pd.concat(rows)
    est = LogisticRegression(max_iter=500).fit(
        data[ALL_FEATURES].to_numpy(np.float32), data["label"]
    )
    model = TrainedModel(
        est, ALL_FEATURES, {"model": "logistic", "family": "Linear", "params_source": "test"}
    )
    model.save(cfg.artifacts_dir)
    return model


def test_inference_code_never_imports_reference() -> None:
    for rel in INFERENCE_MODULES:
        tree = ast.parse((PROJECT_ROOT / "src" / "waypoint" / rel).read_text("utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert node.module != "waypoint.reference", f"{rel} imports waypoint.reference"
            if isinstance(node, ast.Import):
                assert all(a.name != "waypoint.reference" for a in node.names), rel


def test_prediction_is_identical_without_route_file(cfg, trained, tmp_path: Path) -> None:
    src = cfg.dev_dir / "00000010"
    no_route = tmp_path / "no_route"
    shutil.copytree(src, no_route / "00000010")
    (no_route / "00000010" / "00000010.route").unlink()
    a = predict_trip(TripContext.load(cfg.dev_dir, "00000010", cfg), trained, cfg, cfg.hmm)
    b = predict_trip(TripContext.load(no_route, "00000010", cfg), trained, cfg, cfg.hmm)
    assert np.array_equal(a.pred_arc, b.pred_arc) and np.array_equal(a.clf_arc, b.clf_arc)


def test_model_round_trip(cfg, trained) -> None:
    loaded = TrainedModel.load(cfg.artifacts_dir)
    assert loaded.features == ALL_FEATURES
    with pytest.raises(FileNotFoundError, match="No trained model"):
        TrainedModel.load(cfg.artifacts_dir / "missing")


@pytest.fixture
def client(cfg, trained):
    from waypoint.api.app import create_app

    with TestClient(create_app(cfg)) as c:
        yield c


def test_health_and_trips(client) -> None:
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["trips_loaded"] == 1 and h["model"] == "logistic"
    trips = client.get("/trips").json()["trips"]
    assert [t["trip_id"] for t in trips] == ["00000010"]


def test_predict_returns_route_and_server_side_metrics(client, cfg) -> None:
    r = client.post("/predict", json={"trip_id": "00000010"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["predicted_arcs"]) == body["fixes"]
    assert body["metrics"]["reference_available"] is True
    assert body["metrics"]["pointwise_accuracy"] > 0.8
    assert body["route"]["type"] == "FeatureCollection" and body["route"]["features"]
    # no reference arcs travel to the client
    text = json.dumps(body)
    assert "ref_arc" not in text and "reference_route" not in text
    log_lines = (cfg.results_dir / "server.log").read_text("utf-8").strip().splitlines()
    entry = json.loads(log_lines[-1])
    assert entry["path"] == "/predict" and entry["status"] == 200 and entry["trip_id"] == "00000010"
    assert entry["latency_ms"] > 0


def test_errors_use_one_envelope(client) -> None:
    r = client.post("/predict", json={"trip_id": "99999999"})
    assert r.status_code == 404 and r.json()["error"]["code"] == "TRIP_NOT_FOUND"
    r = client.post("/predict", json={"trip_id": "../etc/passwd"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "INVALID_REQUEST"
    r = client.post("/predict", json={})
    assert r.status_code == 422
    assert client.get("/nope").status_code == 404
