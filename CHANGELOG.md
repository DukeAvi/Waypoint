# Changelog

## 1.0.0 (2026-12-11)

First complete version of Waypoint.

- Trip loader with validation and a cleaning report; per-trip UTM projection.
- Monotone alignment of `.route` to per-fix reference arcs, with reliability flags.
- Candidate generation (radius plus K nearest) chosen from a miss-rate grid.
- 21 label-free features in five groups, with a grouped ablation.
- Comparison of 13 classifiers with trip-grouped CV, seeds, bootstrap intervals and
  calibration.
- Optuna TPE study of the selected model (24 trials, stopped early); tuned vs untuned
  comparison. Defaults kept because tuning did not raise CV Top-1.
- HMM/Viterbi decoder with explicit handling of empty candidate sets, GPS gaps and
  disconnected transitions; decoder parameters tuned on out-of-fold probabilities.
- FastAPI service (`/health`, `/trips`, `/predict`) with server-side scoring and JSON
  request logs; static Leaflet UI.
- Error analysis of the decoder's remaining mistakes (`scripts/error_analysis.py`).
- Tests, lint, pre-commit, Dockerfile, and a script that reproduces every
  result from the raw data.
