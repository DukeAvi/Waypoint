# Start the API (laptop 1) on 0.0.0.0:8000.
# Optional: $env:WAYPOINT_SERVE_DIR = "D:\my_trips" to serve another trip directory.
Set-Location (Join-Path $PSScriptRoot "..")
& .\.venv\Scripts\python.exe -m waypoint.api
