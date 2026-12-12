"""Exercise a running Waypoint API from a separate process, the way the UI does.

Calls /health, /trips and POST /predict for every trip the server offers, and
stores responses, client-side latencies and a summary in results/api_runs/.

Usage:
  python scripts/check_api.py                       # http://<this machine's LAN IP>:8000
  python scripts/check_api.py --base-url http://192.168.1.20:8000
"""

from __future__ import annotations

import argparse
import gzip
import json
import socket
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def lan_ip() -> str:
    """Address of the interface used for outbound traffic (no packet is sent)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--out", default=str(ROOT / "results" / "api_runs"))
    args = ap.parse_args()
    base = (args.base_url or f"http://{lan_ip()}:8000").rstrip("/")
    host = base.split("//", 1)[1].split(":", 1)[0]
    kind = "localhost" if host in ("localhost", "127.0.0.1") else "LAN interface"
    out = Path(args.out)
    (out / "responses").mkdir(parents=True, exist_ok=True)

    calls = []
    with httpx.Client(base_url=base, timeout=300) as client:

        def call(method: str, path: str, **kw):
            t0 = time.perf_counter()
            r = client.request(method, path, **kw)
            ms = (time.perf_counter() - t0) * 1000
            calls.append(
                {
                    "method": method,
                    "path": path,
                    "status": r.status_code,
                    "client_latency_ms": round(ms, 1),
                    "request_id": r.headers.get("x-request-id"),
                    **({"body": kw["json"]} if "json" in kw else {}),
                }
            )
            return r

        health = call("GET", "/health").json()
        trips = call("GET", "/trips").json()["trips"]
        per_trip = []
        for t in trips:
            r = call("POST", "/predict", json={"trip_id": t["trip_id"]})
            body = r.json()
            with gzip.open(
                out / "responses" / f"{t['trip_id']}.json.gz", "wt", encoding="utf-8"
            ) as fh:
                json.dump(body, fh)
            if r.status_code != 200:
                per_trip.append({"trip_id": t["trip_id"], "status": r.status_code})
                continue
            m = body["metrics"]
            per_trip.append(
                {
                    "trip_id": t["trip_id"],
                    "status": 200,
                    "fixes": body["fixes"],
                    "scored_fixes": m["scored_fixes"],
                    "accuracy": round(m["pointwise_accuracy"], 4),
                    "classifier_only": round(m["classifier_only_accuracy"], 4),
                    "continuity": round(m["route_continuity"], 4),
                    "route_f1": round(m["route_f1"], 4),
                    "server_ms": body["timings_ms"]["total"],
                    "client_ms": calls[-1]["client_latency_ms"],
                }
            )
        bad = call("POST", "/predict", json={"trip_id": "does-not-exist"})
        invalid = call("POST", "/predict", json={"trip_id": "../x"})

    ok = [p for p in per_trip if p["status"] == 200]
    lat = [p["client_ms"] for p in ok]
    summary = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "base_url": base,
        "base_url_kind": kind,
        "client_host": socket.gethostname(),
        "health": health,
        "requests": len(calls),
        "ok": len(ok),
        "predict_trips": len(trips),
        "latency_ms_median": statistics.median(lat) if lat else None,
        "latency_ms_max": max(lat) if lat else None,
        "pooled_accuracy": sum(p["accuracy"] * p["scored_fixes"] for p in ok)
        / sum(p["scored_fixes"] for p in ok),
        "error_checks": {"unknown_trip": bad.status_code, "invalid_trip_id": invalid.status_code},
        "per_trip": per_trip,
    }
    (out / "client_calls.json").write_text(json.dumps(calls, indent=2), "utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), "utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_trip"}, indent=2))
    for p in per_trip:
        print(p)
    return (
        0 if len(ok) == len(trips) and bad.status_code == 404 and invalid.status_code == 422 else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
