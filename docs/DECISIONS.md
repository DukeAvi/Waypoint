# Decisions

What was decided, why, and where the evidence is. Numbers between `<!-- n:... -->`
markers come from `results/` via `scripts/update_docs.py`.

## D1. Data is read from `data/`, which is not committed

The raw trips (80 training, 10 student_test, about 91 MB) are read from
`waypoint/data/train/` and `waypoint/data/student_test/` (`paths.data_root: data` in
`configs/default.yaml`; `WAYPOINT_DATA_ROOT` overrides it). `data/` is in `.gitignore`:
the trip data is not ours to republish, and anyone running the pipeline copies it in.
Another trip folder can be served with `WAYPOINT_SERVE_DIR`. No raw file is modified;
every stage reads them read-only.

## D2. One UTM zone per trip, chosen from the data

The 90 trips are spread over <!-- n:train_epsg_zones -->25<!-- /n --> UTM zones in the
training set alone, in both hemispheres (see `results/eda/trips.csv`, column `epsg`). A
single projected CRS would distort distances badly for most trips, so each trip is
projected to the WGS84 UTM zone of its median GPS position (EPSG 326xx north, 327xx
south). Within one trip the extent is at most tens of kilometres, where UTM scale error
is below 0.1%. Coordinate order was checked: column 1 is longitude, column 2 latitude,
and every GPS fix lies inside its network's bounding box.

## D3. Reference labels come from a monotone alignment, and some are not trusted

`.route` is a chronological list of arcs with far fewer rows than the track. Each fix is
assigned a route position, non-decreasing in time, that minimises total
fix-to-arc distance (dynamic programming, `waypoint/reference.py`). Plain nearest-arc
assignment would ignore direction and order.

Two rules guard against bad labels:

- a fix more than 30 m from its aligned reference arc is not used for training or
  scoring;
- a trip with more than 25% such fixes is dropped from training and scoring, because its
  `.route` evidently does not cover the drive. Two training trips (00000054 and 00000033)
  fall under this rule (<!-- n:excluded_trips -->00000033, 00000054<!-- /n -->). Only
  <!-- n:route_cover_00000054 -->11%<!-- /n --> of trip 00000054's fixes and
  <!-- n:route_cover_00000033 -->29%<!-- /n --> of trip 00000033's fixes lie within 30 m
  of any arc of their route, in any order: the route files stop early and the drives
  continue well past their last arc.

The candidate miss rate is reported over all fixes of usable trips, not only trusted
fixes, because filtering by residual would make every radius above 30 m look perfect.

## D4. Candidate set: within <!-- n:cand_radius_m -->30<!-- /n --> m plus the <!-- n:cand_k -->8<!-- /n --> nearest arcs

Chosen from a 10 x 9 grid of radius R and K on the training trips
(`results/candidates/grid.csv`, `candidate_miss_rate.png`). Rule: the smallest mean set
size whose miss rate is within 0.25 percentage points of the best miss rate on the grid.
The chosen setting misses <!-- n:cand_miss_rate -->0.68%<!-- /n --> of fixes against a
grid best of <!-- n:cand_best_miss -->0.47%<!-- /n -->, and
<!-- n:cand_misses_far_ref -->100%<!-- /n --> of its misses are fixes whose reference arc
is more than 30 m away, so the remaining misses are reference problems rather than
candidate problems. K is needed on top of R because almost every street is two-way and
the two directed arcs tie on distance.

## D5. Class imbalance: unweighted training, probability outputs kept

About <!-- n:train_positive_rate -->11.4%<!-- /n --> of candidate rows are positive. The
task is a ranking within each fix and the decoder consumes probabilities, so models are
trained unweighted and evaluated with Top-1 (insensitive to the threshold) and log loss.
A balanced-weight variant of the chosen model was run to measure the effect
(`results/comparison/imbalance.csv`).

## D6. Primary selection metric: CV Top-1

Observation-level Top-1 on the 80 training trips (5 trip-grouped folds) is the closest
classifier metric to the route-matching goal. Models within 0.25 pp of the best CV Top-1
are then separated by CV log loss (emission quality for the HMM) and then inference speed.
student_test is reported but plays no part in the choice.

## D7. Decoder parameters tuned on out-of-fold training probabilities

Using in-sample probabilities would make the classifier look more certain than it will
be on new trips, and the decoder would learn to trust it too much. Each training trip is
decoded with probabilities from the fold model that did not see it.

## D8. The UI never receives reference data

The API returns predicted arcs, route geometry, nearby network geometry and aggregate
scores. Reference arcs stay on the server; there is no per-fix correct/incorrect flag
either, since that would reveal the reference indirectly.

## D9. All five feature groups kept

The ablation (`results/ablation/ablation_decision.json`) found every group above the
pre-set threshold, so the model uses all 21 features. Three single features show no effect
on their own and were kept anyway; `docs/FEATURES.md` gives the reasoning and the numbers.

## D10. Tuning kept short, and the model uses its default settings

An Optuna search over XGBoost's settings ran for <!-- n:tune_trials -->24<!-- /n --> trials
(three at a time, 4 threads each) on the same trip-grouped folds as the comparison.
The best settings found did not beat the defaults on seed-averaged CV Top-1
(`docs/MODEL_SELECTION.md`, "Tuning"), so the shipped model uses the defaults, and the
search was stopped there rather than run to the planned 50+ trials. With a gain this flat,
more trials are unlikely to change the conclusion, but that was not tested. Running
trials in parallel means TPE's sequence of proposals is not bit-for-bit reproducible from
the seed; the chosen settings are, since they are refitted.

## D11. `waypoint/` is its own repository

Nothing in the repository refers to files outside it. Lint and tests run locally
(`ruff`, `pytest`, optionally through pre-commit). The Dockerfile has not been built,
since Docker is not installed on the development laptop; the verified route is the
virtualenv plus `python -m waypoint.api`.
