# Features

One row per (GPS fix, candidate arc). Every feature is computed from the projected
track, timestamps, the road network and the candidate table only
(`src/waypoint/features.py`); none touches the reference route. Distances are metres in
the trip's UTM zone. Rows are labelled 1 when the candidate is the fix's aligned
reference arc.

## Candidate generation

Each arc is sampled every 8 m and the samples go into a `scipy.spatial.cKDTree`. A ball
query of radius r + 4 m, followed by exact point-to-segment distance, returns every arc
within r with no false negatives (`tests/test_candidates_features.py` checks this
against brute force). The candidate set is every arc within
<!-- n:cand_radius_m -->30<!-- /n --> m plus the <!-- n:cand_k -->8<!-- /n --> nearest arcs
(widening to 250 m for isolated fixes). On the training trips that gives
<!-- n:train_mean_candidates -->8.7<!-- /n --> candidates per fix and a miss rate of
<!-- n:train_miss_rate -->0.68%<!-- /n -->. The grid behind the choice:

<!-- table:candidate_grid -->
|  | K=1 | K=2 | K=3 | K=4 | K=6 | K=8 | K=10 | K=12 | K=16 |
|---|---|---|---|---|---|---|---|---|---|
| R=5 m | 24.91% | 6.91% | 4.51% | 2.88% | 1.56% | 1.06% | 0.85% | 0.75% | 0.65% |
| R=10 m | 11.07% | 4.42% | 3.16% | 2.25% | 1.36% | 0.96% | 0.79% | 0.70% | 0.63% |
| R=15 m | 4.90% | 2.65% | 2.14% | 1.67% | 1.17% | 0.87% | 0.73% | 0.66% | 0.59% |
| R=20 m | 2.83% | 1.76% | 1.53% | 1.28% | 1.00% | 0.79% | 0.68% | 0.63% | 0.58% |
| R=25 m | 1.90% | 1.32% | 1.20% | 1.05% | 0.89% | 0.73% | 0.64% | 0.61% | 0.57% |
| R=30 m | 1.39% | 1.06% | 0.99% | 0.88% | 0.79% | 0.68% | 0.62% | 0.59% | 0.56% |
| R=40 m | 0.93% | 0.82% | 0.78% | 0.74% | 0.69% | 0.64% | 0.60% | 0.58% | 0.55% |
| R=50 m | 0.79% | 0.73% | 0.70% | 0.69% | 0.65% | 0.62% | 0.58% | 0.57% | 0.54% |
| R=75 m | 0.64% | 0.61% | 0.60% | 0.59% | 0.58% | 0.56% | 0.54% | 0.53% | 0.51% |
| R=100 m | 0.55% | 0.52% | 0.51% | 0.51% | 0.50% | 0.49% | 0.48% | 0.48% | 0.47% |
<!-- /table -->

## The 21 features

| Group | Feature | Meaning | Why |
|---|---|---|---|
| geometry | `dist_m` | perpendicular distance fix to arc | the basic emission signal |
| geometry | `dist_rank` | rank of `dist_m` within the fix (ties share a rank) | relative closeness matters more than absolute in dense areas |
| geometry | `dist_gap_m` | `dist_m` minus the fix's smallest distance | same idea, in metres |
| geometry | `offset_frac` | where the projection falls along the arc, 0 to 1 | projections clamped to an end often mean the wrong arc |
| geometry | `arc_length_m` | arc length | short arcs at junctions are easy to confuse |
| geometry | `dist_to_endpoint_m` | distance from the projection to the nearer arc end | junction proximity |
| heading | `bearing_diff_deg` | angle between arc direction and GPS heading, 0 to 180 | the only per-fix signal that separates the two directed arcs of a two-way street |
| heading | `heading_valid` | 1 if the GPS heading came from at least 4 m of movement | the heading of a stopped vehicle is noise |
| heading | `along_speed_mps` | velocity of the neighbouring fixes projected on the arc direction | signed: positive when moving with the arc |
| heading | `turn_deg` | change between incoming and outgoing GPS bearing | turning fixes sit at junctions |
| motion | `speed_mps` | speed from the neighbouring fixes | slow fixes have unreliable heading; fast ones are on major roads |
| motion | `dt_prev_s`, `dt_next_s` | time to previous and next fix | gaps weaken the neighbour-based features |
| context | `prev_dist_m`, `next_dist_m` | distance from the previous and next fix to this arc | a road the vehicle is on stays close over several fixes |
| context | `window_mean_dist_m` | mean distance of fixes i-3..i+3 to this arc | smooths single noisy fixes |
| topology | `n_candidates` | candidate set size for the fix | crowded areas are harder |
| topology | `n_dense` | candidates within 20 m | same, at closer range |
| topology | `from_in_degree`, `to_out_degree` | degree of the arc's end nodes | junction complexity |
| topology | `is_two_way` | the reverse arc exists | ambiguity flag |

The heading is taken from the narrowest symmetric window (up to ±5 fixes) whose
displacement reaches 4 m; when none does, `bearing_diff_deg` is set to 90 (uninformative)
and `heading_valid` to 0. Tree models would accept NaN, but the linear, KNN and MLP models
would not, and every model gets the same matrix.

## Ablation

LightGBM (200 trees, fixed settings), the same five trip-grouped folds as everything else,
one group or one feature removed at a time (`results/ablation/`). A group earns its place
if removing it lowers CV Top-1 by at least 0.1 pp or raises CV log loss by at least 1%.

<!-- table:ablation_groups -->
| Removed | CV Top-1 | Change (pp) | CV log loss | Earns its place |
|---|---|---|---|---|
| nothing (all features) | 87.4% | - | 0.0872 | - |
| geometry | 83.3% | -4.04 | 0.1120 | yes |
| heading | 62.1% | -25.25 | 0.1654 | yes |
| motion | 87.1% | -0.26 | 0.0983 | yes |
| context | 86.6% | -0.75 | 0.0913 | yes |
| topology | 87.0% | -0.39 | 0.0922 | yes |
<!-- /table -->

Every group earns its place. Heading matters most by far
(<!-- n:ablation_drop_heading_delta -->-25.25<!-- /n --> pp without it), because nearly
every street is a pair of directed twin arcs at the same distance and only the direction
of travel separates them.

Removing single features moves CV Top-1 by a few tenths of a point at most, and most of
those changes are inside one fold-level standard error. Three features show no effect by
the rule above: <!-- n:ablation_no_effect -->dist_to_endpoint_m, along_speed_mps, turn_deg<!-- /n -->.
They were kept. The rule was set at group level before the run, single-feature deltas
this small are mostly noise, and their information overlaps other features in the same
group (for example `dist_to_endpoint_m` with `offset_frac`). Dropping
`dist_to_endpoint_m` alone lowered CV log loss by
<!-- n:ablation_feat_dist_to_endpoint_m_ll_rel -->-2.4%<!-- /n -->, which is the one result
that argues for removal; it was not chased further.

Per-feature results are in `results/ablation/ablation_summary.csv` and
`results/ablation/ablation.png`.
