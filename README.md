# Waypoint

Waypoint takes a GPS track and the road network around it and works out which road arc
the vehicle was on at every fix. A gradient-boosted classifier scores the candidate arcs
near each fix, and a hidden Markov model decodes the most plausible connected route from
those scores. A FastAPI server runs the whole pipeline on request, and a browser UI shows
the result on a map.

- **<!-- n:hmm_student_test_tuned_acc -->92.49%<!-- /n --> of GPS fixes matched to the right road** on 10 held-out trips, up
  from <!-- n:hmm_student_test_tuned_clf -->88.24%<!-- /n --> for the classifier alone. Decoding improved every trip and raised
  route continuity from <!-- n:hmm_student_test_tuned_clf_cont -->92.1%<!-- /n --> to <!-- n:hmm_student_test_tuned_cont -->98.6%<!-- /n -->.
- **13 classifiers compared** (linear models to gradient boosting and MLPs) with 5-fold
  cross-validation grouped by trip, three seeds and trip-bootstrap confidence intervals.
- **Served end to end:** FastAPI matches a trip in a median <!-- n:api_latency_median_ms -->611<!-- /n --> ms, and a Leaflet UI
  draws the route. The reference routes never leave the server.

![Trip 00000056 from student_test at a cloverleaf: the classifier alone jumps between loops and frontage roads, Viterbi follows the reference](results/decoding/maps/readme_00000056.png)

*Trip 00000056 (student_test) at a motorway cloverleaf, 90 fixes. Green: reference route;
orange: decoded route; dashed purple: arcs the classifier picks on its own; purple dots:
fixes the classifier got wrong and the decoder got right. The trip is picked by
`scripts/readme_map.py` (most such corrections among trips the decoder matches at 85% or
better) and its gain is close to the average. The whole-trip maps are in
`results/decoding/maps/`.*

Every number in this README is pasted from `results/` by `scripts/update_docs.py`.

## What it does

Each trip comes as four files: `.track` (longitude, latitude, time), `.nodes` and
`.arcs` (a directed road network clipped around the drive) and `.route` (the reference
arcs in driving order, used only for training and scoring). For each GPS fix Waypoint:

1. collects candidate arcs: every arc within <!-- n:cand_radius_m -->30<!-- /n --> m plus
   the <!-- n:cand_k -->8<!-- /n --> nearest;
2. computes 21 features per candidate (distance, heading agreement, speed, neighbouring
   fixes, local topology);
3. scores each candidate with XGBoost: the probability that it is the arc being driven;
4. runs Viterbi over the candidates of all fixes, with transitions that compare the
   network distance between two candidates to the straight-line distance between the
   fixes;
5. joins the decoded arcs with shortest network paths into a connected route.

The API returns the predicted arc for every fix and the route. It then scores the
prediction against the reference route, which only the server can read, and returns
just the scores.

## Results

On the 10 held-out test trips (`student_test`), which played no part in fitting, selection
or tuning:

| | Classifier only | Classifier + Viterbi |
|---|---|---|
| Fix-level accuracy (trusted fixes) | <!-- n:hmm_student_test_tuned_clf -->88.24%<!-- /n --> | <!-- n:hmm_student_test_tuned_acc -->92.49%<!-- /n --> |
| Fix-level accuracy (all fixes) | <!-- n:hmm_student_test_tuned_clf_all -->87.95%<!-- /n --> | <!-- n:hmm_student_test_tuned_acc_all -->92.20%<!-- /n --> |
| Route continuity | <!-- n:hmm_student_test_tuned_clf_cont -->92.1%<!-- /n --> | <!-- n:hmm_student_test_tuned_cont -->98.6%<!-- /n --> |
| Route F1 (arc sets) | <!-- n:hmm_student_test_tuned_clf_route_f1 -->0.874<!-- /n --> | <!-- n:hmm_student_test_tuned_route_f1 -->0.972<!-- /n --> |
| Route edit similarity (arc sequences) | <!-- n:hmm_student_test_tuned_clf_edit -->0.592<!-- /n --> | <!-- n:hmm_student_test_tuned_edit -->0.889<!-- /n --> |

Decoding improved every one of the <!-- n:hmm_student_test_tuned_trips -->10<!-- /n -->
trips. The gain is <!-- n:hmm_student_test_tuned_delta -->+4.24<!-- /n --> points, with
95% interval <!-- n:hmm_student_test_tuned_ci -->[+3.17, +5.17]<!-- /n --> from resampling whole trips. The same API, called over
the network, gave <!-- n:api_accuracy -->92.49%<!-- /n --> pooled over the
10 trips. The median request took <!-- n:api_latency_median_ms -->611<!-- /n --> ms.

Thirteen classifiers were compared on the same features and folds; the top of the table
(CV is 5 folds grouped by trip over the training trips, mean ± s.d.):

<!-- table:model_comparison_compact -->
| Model | Family | CV macro F1 | CV Top-1 | Test Top-1 [95% CI] | Test macro F1 | Test log loss | Route continuity | Inference ms / 1k rows |
|---|---|---|---|---|---|---|---|---|
| XGBoost | Boosting | 0.928 ± 0.028 | 87.9 ± 5.0 | 88.3 [82.1, 93.1] | 0.931 | 0.0665 | 92.1% | 1.18 |
| LightGBM | Boosting | 0.927 ± 0.028 | 87.8 ± 5.0 | 88.1 [82.0, 92.9] | 0.930 | 0.0681 | 91.9% | 4.93 |
| CatBoost | Boosting | 0.927 ± 0.028 | 87.8 ± 4.9 | 88.0 [81.8, 92.7] | 0.930 | 0.0673 | 92.0% | 0.15 |
| Random forest | Bagging ensemble | 0.927 ± 0.028 | 87.5 ± 4.9 | 87.6 [81.2, 92.3] | 0.928 | 0.0687 | 91.3% | 2.95 |
| HistGradientBoosting | Boosting | 0.925 ± 0.028 | 87.3 ± 4.9 | 87.3 [81.0, 92.0] | 0.926 | 0.0922 | 90.9% | 3.31 |
| MLP, 3 hidden layers | Neural network | 0.921 ± 0.028 | 87.1 ± 4.9 | 87.7 [81.5, 92.5] | 0.926 | 0.0729 | 92.1% | 0.57 |
| Extra trees | Bagging ensemble | 0.922 ± 0.027 | 87.0 ± 4.5 | 86.3 [79.3, 91.7] | 0.920 | 0.0822 | 90.4% | 3.06 |
| Decision tree | Tree | 0.921 ± 0.030 | 86.9 ± 5.2 | 86.7 [79.4, 92.3] | 0.922 | 0.0827 | 90.3% | 0.09 |
| MLP, 1 hidden layer | Neural network | 0.920 ± 0.027 | 86.9 ± 4.7 | 87.0 [80.3, 92.1] | 0.923 | 0.0768 | 90.8% | 0.14 |
| Logistic regression | Linear | 0.906 ± 0.027 | 86.6 ± 4.5 | 85.9 [78.3, 91.6] | 0.907 | 0.0996 | 90.5% | 0.07 |
| SGD (log loss) | Linear (SGD) | 0.907 ± 0.026 | 86.5 ± 4.5 | 85.9 [78.3, 91.6] | 0.908 | 0.1007 | 90.5% | 0.07 |
| k-nearest neighbours | Instance-based | 0.900 ± 0.027 | 84.9 ± 4.5 | 85.1 [78.3, 90.7] | 0.902 | 0.1575 | 90.3% | 132.44 |
| Gaussian naive Bayes | Probabilistic | 0.735 ± 0.014 | 82.8 ± 5.9 | 80.8 [75.4, 85.6] | 0.723 | 1.3604 | 89.4% | 0.21 |
<!-- /table -->

The full comparison with precision, recall, training time and configuration is in
`results/model_comparison.md`; the reasoning is in `docs/MODEL_SELECTION.md`.

### Decisions that needed numbers

**Choosing XGBoost.** The rule, fixed in advance, was highest CV Top-1, then lowest CV log
loss among models within 0.25 points. XGBoost, LightGBM and CatBoost were all within
0.25 points; XGBoost also had the lowest log loss.

**Defaults kept after tuning.** <!-- n:tune_trials -->24<!-- /n --> Optuna trials matched the
default XGBoost configuration in CV Top-1, and the defaults are
<!-- n:tuned_infer_slowdown -->7<!-- /n --> times faster at inference, so they were kept (decision D10).

**Heading is the feature that matters.** Removing the heading group drops CV Top-1 by
<!-- n:ablation_drop_heading_delta -->-25.25<!-- /n --> points. In the median training trip,
<!-- n:train_twin_frac -->95%<!-- /n --> of arcs come in opposite-direction pairs at
identical distance from the fix. Only the direction of travel tells them apart.

**Not every reference is trusted.** The `.route` files are aligned to the fixes by a
monotone dynamic program. On train, <!-- n:train_align_far -->12.5%<!-- /n --> of fixes end
up more than 30 m from their reference arc. Two trips account for most of that: their
route files stop early. Those trips (<!-- n:excluded_trips -->00000033, 00000054<!-- /n -->)
are excluded, and remaining fixes over 30 m are left out of training and scoring
(`docs/DATA_NOTES.md`).

![Per-trip change from decoding](results/decoding/per_trip_delta.png)

## Quickstart

Requires Python 3.12. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
.\.venv\Scripts\python -m pip install -e .
```

The trips are not in the repository. Copy the `train` and `student_test` trip folders
into `data/` (so `data/train/00000001/00000001.track` exists), or set `WAYPOINT_DATA_ROOT` to the
folder that holds them. The trained model
(`artifacts/`) is in the repository, so the server runs without retraining:

```powershell
.\.venv\Scripts\python -m waypoint.api
```

Then open `http://localhost:8000/ui/` and pick a trip; it runs straight away. The
moon/sun button switches between the light and dark themes, and `?trip=<id>` in the address
opens a trip directly.

![The UI after a prediction](docs/images/ui_trip_00000076.png)

## How it works

`docs/METHODOLOGY.md` describes every stage and every metric; this is the short version.

- **Projection.** Each trip is projected to its own UTM zone. The trips span
  <!-- n:train_epsg_zones -->25<!-- /n --> zones on both hemispheres.
- **Labels.** The `.route` arcs are aligned to the fixes in time order. Each fix's label
  is the arc it was assigned.
- **Candidates.** A KD-tree over arcs sampled every 8 m, with an exact point-to-segment
  check. R and K come from a grid search on the training trips. The chosen setting
  misses <!-- n:cand_miss_rate -->0.68%<!-- /n --> of training fixes. Every one of those
  misses has a reference arc more than 30 m away.
- **Features.** 21 features in five groups; each group was checked by ablation
  (`docs/FEATURES.md`).
- **Classifier.** XGBoost (<!-- n:xgboost_config -->n_estimators=400, learning_rate=0.05, max_depth=7<!-- /n -->). It is trained on
  <!-- n:train_usable_trips -->78<!-- /n --> usable training trips.
- **Decoder.** Emission: log classifier probability plus a small distance term. Transition:
  `-|network distance - GPS distance| / β`, with network distances from a bounded,
  cached Dijkstra. Infeasible transitions get a finite penalty, so a broken network
  cannot make a sequence impossible. Large time gaps restart the chain, and fixes
  without candidates are bridged. Each of these cases has a unit test.
- **Serving.** The model, decoder settings and every trip's network are loaded once at
  startup. `/predict` runs the pipeline. The reference is read only afterwards, by a
  separate scoring module. Tests check that the inference code cannot import the
  reference loader and that deleting `.route` leaves predictions unchanged.

## Repository layout

```text
configs/default.yaml     every setting: paths, candidates, features, models, HMM, API
src/waypoint/            the package
  io.py geo.py network.py context.py      data loading, projection, road graph
  reference.py           .route alignment (training and scoring only)
  candidates.py features.py dataset.py    candidate generation, features, parquet cache
  models.py training.py metrics.py        model registry, grouped CV, metrics
  hmm.py inference.py evaluation.py       decoder, prediction path, server-side scoring
  api/                   FastAPI app, schemas, service
  viz/maps.py            Folium maps and PNG export
  experiments/           one module per pipeline stage (eda ... decode)
ui/                      static map UI (Leaflet vendored)
scripts/                 tables, doc update, API check, error analysis, run scripts
tests/                   pytest suite (synthetic grid network plus real-data checks)
artifacts/               final model and decoder configuration
results/                 every metric, table, figure, map and run log
docs/                    data notes, features, methodology, model selection,
                         decisions, deployment
```

## Reproducing the results

Each stage writes a JSON record to `results/logs/` with the seed, full configuration,
config hash, git commit, command and timestamp.

```powershell
.\.venv\Scripts\python -m waypoint all
```

runs `eda`, `candidates`, `features`, `ablation`, `compare`, `tune` and `decode` in
order. Stages can also run one at a time with `python -m waypoint <stage>` or the
Makefile targets. On a 12-thread laptop the model comparison took
<!-- n:stage_compare_minutes -->109<!-- /n --> minutes and the tuning search
<!-- n:tune_span_minutes -->79<!-- /n --> minutes; the other stages take minutes. Then:

```powershell
.\.venv\Scripts\python scripts/error_analysis.py
.\.venv\Scripts\python scripts/readme_map.py
.\.venv\Scripts\python scripts/make_tables.py
.\.venv\Scripts\python scripts/update_docs.py
```

`bash scripts/run_all.sh` does all of this from a clean `results/`. It also starts the
API, runs `scripts/check_api.py` against it, stops it, and runs ruff and pytest.

## Deployment

`docs/DEPLOYMENT.md` covers running the API (any trip folder via `WAYPOINT_SERVE_DIR`)
and opening the UI from another machine by LAN address. It also covers the Windows firewall rule. A Dockerfile for the
API is included.

## Acknowledgements

Road maps © OpenStreetMap contributors. Leaflet (BSD-2-Clause) is vendored in `ui/vendor/leaflet/`. The HMM
transition follows Newson and Krumm, "Hidden Markov map matching through noise and
sparseness" (2009). MIT licence.
