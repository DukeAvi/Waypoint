# Methodology

How Waypoint turns a GPS track into a sequence of road arcs, and how every reported
number was produced. Data facts are in `docs/DATA_NOTES.md`, features in
`docs/FEATURES.md`, the model choice in `docs/MODEL_SELECTION.md` and individual
decisions in `docs/DECISIONS.md`. Numbers between `<!-- n:... -->` markers are pasted from
`results/` by `scripts/update_docs.py`.

## Pipeline

```text
 .track ─► clean (io.py) ─► project to trip UTM zone (geo.py)
                                   │
 .nodes/.arcs ─► RoadNetwork ─► densified-arc KD-tree (candidates.py)
                                   │
                 candidates per fix: within R metres  ∪  K nearest arcs
                                   │
                 21 features per (fix, candidate)  (features.py)
                                   │
                 classifier: P(candidate is the arc being driven)
                                   │
                 HMM + Viterbi over candidates (hmm.py)  ─► one arc per fix
                                   │
                 shortest paths between decoded arcs ─► connected route

 .route ─► monotone alignment (reference.py) ─► per-fix labels
           used only to train, tune and score; never read at inference
```

Every stage is a function of `configs/default.yaml` and is run by
`python -m waypoint <stage>`. Each run writes `results/logs/<time>_<stage>.json` with the
seed, full config, config hash, git commit and dirty flag, command line, Python version
and platform.

## Splits

- **train**: the 80 training trips. All fitting happens here. Two of them are excluded
  from training and scoring because their reference routes cover too little of the drive
  (`docs/DATA_NOTES.md`), leaving <!-- n:train_usable_trips -->78<!-- /n --> usable trips.
- **Cross-validation**: 5 folds grouped by trip (`GroupKFold`), saved once to
  `results/folds.json` and reused by the ablation, the model comparison, the tuning and
  the decoder tuning, so every stage sees the same splits. No trip contributes fixes to
  both sides of a fold.
- **student_test**: the 10 development trips. Models are refit on all usable training
  trips and then evaluated here. Nothing is fitted, selected or tuned on these trips; they
  are a development check that the cross-validated picture holds on unseen trips.

Learned preprocessing (the scalers of the linear models, k-NN and MLPs) sits inside a
scikit-learn `Pipeline`, so it is refit on the training rows of each fold.

## Labels

A candidate row is positive when its arc is the reference arc that the monotone alignment
assigned to that fix. Fixes more than 30 m from their reference arc carry no trusted label
and are left out of training and scoring. Around
<!-- n:train_positive_rate -->11.4%<!-- /n --> of trusted training rows are positive.

## Candidates

`CandidateIndex` samples every arc every 8 m, puts the samples in a KD-tree, queries it
with a margin and then computes the exact point-to-segment distance, so no arc within the
radius is missed. A fix's candidates are every arc within R metres plus its K nearest
arcs; if neither yields anything within 250 m the fix has no candidates and is left
unmatched. R = <!-- n:cand_radius_m -->30<!-- /n --> m and K = <!-- n:cand_k -->8<!-- /n -->
came from a grid search on the training trips (decision D4), giving
<!-- n:train_mean_candidates -->8.7<!-- /n --> candidates per fix and a miss rate of
<!-- n:train_miss_rate -->0.68%<!-- /n --> on train and
<!-- n:student_test_miss_rate -->0.13%<!-- /n --> on student_test. A miss caps every model:
no classifier or decoder can pick an arc that is not a candidate.

## Classifiers

Each model scores candidate rows independently; the prediction for a fix is its
highest-scoring candidate. The metrics, all computed by `waypoint/metrics.py`:

- **Top-1 accuracy**: share of trusted fixes whose top candidate is the reference arc.
  This is the selection metric because it is what the task asks for at the fix level.
- **Macro F1, precision, recall, log loss**: on the binary candidate rows, threshold 0.5.
- **Route continuity**: share of consecutive fix pairs whose predicted arcs are the same
  arc or joined in the network, allowing for the distance the vehicle could plausibly
  travel in the time between them. A jump to the opposite-direction twin counts as a
  break.
- **Uncertainty**: CV numbers are mean ± standard deviation over the 5 folds. Test numbers
  carry 95% intervals from 2000 bootstrap resamples of whole trips, which respects the
  dependence between fixes of one trip. Model-versus-model comparisons use a paired trip
  bootstrap.
- **Seeds**: stochastic models run with seeds 11, 23 and 47 and are averaged.
  Deterministic models run once.

## Tuning

Optuna's TPE sampler (multivariate, seeded) searches the chosen model's hyperparameters.
The objective is mean CV Top-1 over the same five folds, with median pruning after each
fold. Trials, durations and every fold's score are stored in a SQLite study
(`results/tuning/optuna.db`), so the search resumes after an interruption. The tuned
parameters replace the defaults only if they raise CV Top-1; the comparison with the
untuned model on student_test is reported either way.

## Sequence decoding

A hidden Markov model with the candidates of each fix as states, decoded with Viterbi in
log space (`waypoint/hmm.py`):

- **Emission**: `w_e · log p(c) − w_d · ½ (d / σ)²`, where `p(c)` is the classifier
  probability and `d` the fix-to-arc distance. With `w_d = 0` the classifier alone
  supplies the evidence.
- **Transition** (after Newson and Krumm, 2009): `−|route(u, v) − gps(i, j)| / β`, where
  `route` is the directed network distance from the projection on arc u to the projection
  on arc v (rest of u, shortest node path, start of v) and `gps` the straight-line
  distance between the fixes. Network distances come from a bounded Dijkstra, cached per
  start node per trip.
- **Bound**: transitions whose route is longer than
  `min(max_route, factor · gps + slack)` are infeasible.

Three edge cases are handled explicitly, each with its own unit test in
`tests/test_hmm.py`:

- **Empty candidate set**: the fix gets no state, is reported unmatched, and the chain
  bridges from the previous matched fix to the next with their real displacement.
- **Large time gap**: above `gap_reset_s` the chain restarts with a uniform transition, so
  no path is invented across the gap.
- **Disconnected candidates**: an infeasible transition gets a finite log penalty rather
  than −∞, so a broken network can never make the whole sequence impossible; those steps
  are flagged `disconnected` and the reconstructed route starts a new segment there.

The decoder's seven parameters were tuned with Optuna on the out-of-fold classifier
probabilities of the training trips (each trip decoded with probabilities from a model
that never saw it), maximising pointwise accuracy. The student_test trips played no part.
Lattices are built once with the widest bounds in the search space and the tuned bounds
are applied during decoding, so each trial only reruns Viterbi.

The decoded arcs plus the shortest network paths between consecutive distinct arcs give
the reconstructed route, which is compared with the reference route as a set (route F1)
and as a sequence (1 − normalised edit distance).

## Inference and serving

`waypoint/inference.py` is the only path from a trip to a prediction. It reads `.track`,
`.nodes` and `.arcs` and never imports `waypoint/reference.py`; a test parses the import
graph to enforce that, and another test deletes `.route` and checks that predictions are
unchanged. The API (`waypoint/api/`) loads the model and every trip's network once at
startup. Scoring against the reference happens in a separate server-side module
(`waypoint/evaluation.py`) after the prediction is made, and the response carries only the
resulting numbers, never the reference arcs.

## Leakage checks

- Folds are grouped by trip and fixed in `results/folds.json`.
- Arc ids are local to each trip, so no model can memorise arc ids across trips.
- No feature uses the reference: features depend on the track, the network and the
  candidate set only (checked by the import test above).
- Scalers are inside pipelines, refit per fold.
- student_test is never passed to a fit, a selection rule or a tuner; the code paths that
  load it only call `predict`.
- The gap between training-trip accuracy and CV accuracy is reported per model in
  `results/model_comparison.csv` (`train_probe_top1`), to make overfitting visible.
