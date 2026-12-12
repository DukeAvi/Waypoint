# Serve the UI on http://localhost:5500.
# Open http://localhost:5500/?api=http://<api-host>:8000
param([int]$Port = 5500)
Set-Location (Join-Path $PSScriptRoot "..\ui")
python -m http.server $Port
