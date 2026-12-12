# Deployment

The API machine holds the model, decoder, road networks and reference routes. The UI is
a static page that can run on the same machine or another one on the network. The UI sends a trip id; the API runs the
whole pipeline, scores the prediction against its own reference data and returns the
route and aggregate numbers. The API console prints one JSON line per request.

## API

```powershell
cd waypoint
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m pip install -e .
```

`artifacts/` (model and decoder config) is committed, so no training is needed to serve.

Point the server at any trip folder (one folder per trip, same format as the training
data; `.route` files stay on the server):

```powershell
$env:WAYPOINT_SERVE_DIR = "D:\my_trips"
.\.venv\Scripts\python -m waypoint.api
```

Without `WAYPOINT_SERVE_DIR` it serves `student_test`. It listens on `0.0.0.0:8000`
(`WAYPOINT_API_HOST`, `WAYPOINT_API_PORT` change that). Startup loads the model, decoder
settings and every trip's network and spatial index once; the log line
`loaded model ... and N trips` means it is ready. Each request then prints a line like
this one, copied from the recorded run in `results/api_runs/server.log`:

<!-- table:api_log_example -->
```text
{"ts": "2026-12-12T10:02:25+0530", "request_id": "74c48e964236", "client": "10.3.0.255", "method": "POST", "path": "/predict", "status": 200, "latency_ms": 338.3, "trip_id": "00000091", "accuracy": 0.9118993135011442}
```
<!-- /table -->

They are also appended to `results/api_runs/server.log`.

### Find the LAN address

```powershell
ipconfig
```

Use the IPv4 address of the Wi-Fi or Ethernet adapter both machines share, for example
`192.168.1.20`. On macOS or Linux: `ipconfig getifaddr en0` or `hostname -I`.

### Open the firewall port (Windows, admin PowerShell)

```powershell
New-NetFirewallRule -DisplayName "Waypoint API 8000" -Direction Inbound -Protocol TCP -LocalPort 8000 -Action Allow -Profile Private
```

If the network is marked Public, either switch it to Private in Windows settings or use
`-Profile Any` for the demo and remove the rule afterwards:

```powershell
Remove-NetFirewallRule -DisplayName "Waypoint API 8000"
```

Check from the UI machine before opening the UI:

```powershell
curl.exe http://192.168.1.20:8000/health
```

## UI

The UI is three static files plus a vendored copy of Leaflet; it needs Python only to be
served (or any static file server).

```powershell
cd waypoint\ui
python -m http.server 5500
```

Open `http://localhost:5500/?api=http://192.168.1.20:8000`. The API address can also be
typed into the field at the top of the page; it is remembered in the browser. The
basemap tiles need internet access; without it the road network and route still draw on
a plain background.

For a single-machine setup, the API also serves the UI at `http://localhost:8000/ui/`.

## Docker (optional)

```bash
docker build -t waypoint-api .
docker run --rm -p 8000:8000 -v "/path/to/trips:/data/trips:ro" waypoint-api
```

The image has not been built yet (no Docker on the development laptop).

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| UI says "Cannot reach ..." | wrong IP, server not running, or firewall rule missing; test with `curl.exe` from the UI machine |
| `/health` works from the API machine but not the UI machine | firewall, or machines on different networks (guest Wi-Fi often isolates clients) |
| `TRIP_NOT_FOUND` | `WAYPOINT_SERVE_DIR` points at the wrong folder; `/trips` lists what the server sees |
| `No trained model in artifacts` | `artifacts/` missing; it is committed, or regenerate with `python -m waypoint tune` |
| metrics show `reference_available: false` | that trip folder has no `.route` on the API machine |
