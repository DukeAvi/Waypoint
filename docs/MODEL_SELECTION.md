# Model selection

Thirteen classifiers from <!-- n:n_families -->8<!-- /n --> families were trained on the same
candidate rows and features, cross-validated on the same five trip-grouped folds and then
refit on all usable training trips and evaluated on the 10 student_test trips. Code:
`waypoint/experiments/compare.py`; outputs: `results/comparison/` and
`results/model_comparison.{csv,md}`. Numbers between `<!-- n:... -->` markers and the tables
are pasted from those files by `scripts/update_docs.py`.

## Results

CV columns are mean ± standard deviation across the five folds (Top-1 in %). Test Top-1
carries a 95% interval from resampling whole trips. Route continuity is the classifier's
own argmax sequence, before any decoding.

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

The full table, with precision, recall, training time and configuration, is
`results/model_comparison.md`.

![CV macro F1](../results/comparison/figures/cv_macro_f1.png)

![Student_test Top-1 and macro F1](../results/comparison/figures/student_test_top1_macro_f1.png)

![Log loss](../results/comparison/figures/log_loss.png)

## How much of the spread is noise

Three different sources of variation, from small to large:

- **Seeds.** Stochastic models were run with three seeds. The standard deviation of their CV Top-1 across
  seeds is between <!-- n:seed_std_min_pp -->0.01<!-- /n --> and <!-- n:seed_std_max_pp -->0.09<!-- /n --> percentage points (`cv_top1_seed_std` in the full table), so
  seed noise does not affect the ranking.
- **Trips.** The fold standard deviation of CV Top-1 is between
  <!-- n:fold_std_min_pp -->4.5<!-- /n --> and <!-- n:fold_std_max_pp -->5.9<!-- /n --> points for every model.
  That is not model instability: the folds contain different trips and some trips are
  much harder than others. Every model moves up and down together from fold to fold.
- **student_test.** With only 10 trips the chosen model's 95% interval is
  <!-- n:chosen_test_ci_width_pp -->10.9<!-- /n --> points wide, wider
  than the whole spread between the twelve best models. A single student_test number
  cannot separate them.

Because all models are scored on the same trips, a paired comparison is far sharper than
the separate intervals. Resampling trips and taking the difference to the chosen model
each time gives the intervals below; <!-- n:models_inside_noise -->0<!-- /n --> of the other
twelve models are inside noise of the chosen one on student_test.

<!-- table:significance -->
| Model | XGBoost minus model, test Top-1 (pp) | 95% CI (pp) | Inside noise |
|---|---|---|---|
| CatBoost | +0.30 | [+0.18, +0.52] | no |
| Decision tree | +1.58 | [+0.50, +2.71] | no |
| Extra trees | +1.99 | [+1.20, +2.91] | no |
| Gaussian naive Bayes | +7.54 | [+5.08, +11.16] | no |
| HistGradientBoosting | +1.05 | [+0.93, +1.22] | no |
| k-nearest neighbours | +3.27 | [+2.25, +4.20] | no |
| LightGBM | +0.20 | [+0.04, +0.35] | no |
| Logistic regression | +2.47 | [+1.29, +3.86] | no |
| MLP, 3 hidden layers | +0.59 | [+0.41, +0.86] | no |
| MLP, 1 hidden layer | +1.30 | [+0.82, +1.89] | no |
| Random forest | +0.74 | [+0.50, +0.97] | no |
| SGD (log loss) | +2.46 | [+1.30, +3.81] | no |
| XGBoost | +0.00 | [+0.00, +0.00] | yes |
<!-- /table -->

## The choice

The rule was fixed before the run (decision D6): highest CV Top-1; among models within
0.25 points of the best, lowest CV log loss; then fastest inference. student_test plays no
part. XGBoost, LightGBM and CatBoost were all within 0.25 points; XGBoost had both the
highest CV Top-1 (<!-- n:xgboost_cv_top1 -->87.9%<!-- /n -->) and the lowest CV log loss
(<!-- n:xgboost_cv_log_loss -->0.0715<!-- /n -->), so the speed tie-breaker was not needed.
**<!-- n:chosen_model -->XGBoost<!-- /n -->** was selected.

The margin is small. CatBoost is <!-- n:catboost_speed_vs_chosen -->8<!-- /n --> times faster at inference and
<!-- n:catboost_cv_gap_to_chosen_pp -->0.1<!-- /n --> points below XGBoost on CV Top-1, and either would have been a defensible pick. On student_test the
paired difference to CatBoost is
<!-- n:sig_catboost -->+0.30 pp<!-- /n -->, outside noise but small next to what the HMM
decoder adds later.

Why the selection metric is CV Top-1 and not macro F1: the task is to pick one arc per
fix, and Top-1 measures exactly that. Macro F1 on candidate rows depends on a 0.5
threshold that the decoder never uses, and it rewards getting the easy negatives right.
Log loss is the second criterion because the decoder consumes the probabilities directly,
so calibration matters for the next stage.

![Selection summary](../results/comparison/figures/selection_summary.png)

What else the comparison shows:

- **Boosting and bagging ensembles lead, by small margins.** The four best are gradient
  boosting and random forest. The features interact (a small distance matters only when
  the heading agrees), which trees capture without manual interaction terms.
- **Linear models are close behind.** Logistic regression is
  <!-- n:logistic_cv_gap_to_chosen_pp -->1.3<!-- /n --> points below XGBoost on CV Top-1 and trains in seconds. Most of the signal is
  in a few strong features (distance, heading difference), which a linear model can use
  directly.
- **Gaussian naive Bayes ranks candidates acceptably but its probabilities are poor**
  (CV log loss <!-- n:gaussian_nb_cv_log_loss -->1.2332<!-- /n -->). The features are
  strongly correlated, so its independence assumption multiplies the same evidence several
  times and pushes probabilities to 0 or 1.
- **k-NN is the slowest at inference** (<!-- n:knn_infer_ms -->132.44<!-- /n --> ms per 1,000
  rows, <!-- n:knn_slowdown_vs_chosen -->112<!-- /n --> times XGBoost) and among the weakest, because it was trained on a
  subsample of 150,000 rows to keep the distance search tractable.

## Tuning

XGBoost's hyperparameters were searched with Optuna's TPE sampler on the same five
trip-grouped folds, maximising mean CV Top-1 (`waypoint/experiments/tune.py`, function
`search_space`). The search ran
<!-- n:tune_trials -->24<!-- /n --> trials (<!-- n:tune_complete -->23<!-- /n --> complete,
<!-- n:tune_pruned -->1<!-- /n --> pruned), fewer than planned (decision D10). The best
parameters were then refit and evaluated exactly like the untuned model: same folds, same
three seeds, same metrics.

<!-- table:tuned_vs_untuned -->
| Model | CV macro F1 | CV Top-1 | Test Top-1 [95% CI] | Test macro F1 | Test log loss | Inference ms / 1k rows | Train s | Optimisation cost |
|---|---|---|---|---|---|---|---|---|
| untuned (defaults) | 0.9278 ± 0.0280 | 87.86 ± 4.97 | 88.32 [82.1, 93.1] | 0.9305 | 0.0665 | 1.18 | 23.7 | - |
| tuned (Optuna TPE) | 0.9275 ± 0.0283 | 87.84 ± 5.02 | 88.56 [82.5, 93.1] | 0.9313 | 0.0659 | 8.44 | 111.8 | 189 min of summed trial time, 24 trials |
<!-- /table -->

<!-- table:best_params -->
| Hyperparameter | Best value |
|---|---|
| n_estimators | 772 |
| learning_rate | 0.02684 |
| max_depth | 11 |
| min_child_weight | 3.981 |
| subsample | 0.5159 |
| colsample_bytree | 0.6106 |
| gamma | 0.5161 |
| reg_lambda | 1.948 |
<!-- /table -->

Tuning changed CV Top-1 by <!-- n:tune_cv_delta_pp -->-0.01<!-- /n --> pp and student_test
Top-1 by <!-- n:tune_test_delta_pp -->+0.24<!-- /n --> pp. Final parameters:
<!-- n:final_params_source -->untuned defaults<!-- /n -->.

![Optimisation history](../results/tuning/optimisation_history.png)

![Parameter importance](../results/tuning/param_importance.png)

## Probability quality

![Calibration](../results/comparison/figures/calibration.png)

Every model except naive Bayes lies close to the diagonal; logistic regression and SGD
over-predict slightly around 0.25. Naive Bayes is badly over-confident: candidates it
scores near 1 are positive far less often than that. The calibration data is in `results/comparison/calibration.csv`.

## Class imbalance

About <!-- n:train_positive_rate -->11.4%<!-- /n --> of candidate rows are positive. The
chosen model was trained once more with the positive class up-weighted to balance the
classes (`scale_pos_weight` computed from the training rows):

<!-- table:imbalance -->
| Weighting | CV Top-1 | CV macro F1 | CV log loss | Test Top-1 | Test macro F1 | Test precision | Test recall | Test log loss |
|---|---|---|---|---|---|---|---|---|
| unweighted | 87.9% | 0.928 | 0.0715 | 88.2% | 0.931 | 0.890 | 0.864 | 0.0669 |
| balanced | 87.9% | 0.904 | 0.1064 | 88.3% | 0.903 | 0.730 | 0.964 | 0.1056 |
<!-- /table -->

Weighting leaves CV Top-1 unchanged (<!-- n:imb_unweighted_cv_top1 -->87.9%<!-- /n --> and
<!-- n:imb_balanced_cv_top1 -->87.9%<!-- /n -->): it shifts every candidate's score
of a fix in the same direction, so the ranking within a fix barely moves. It raises
recall from <!-- n:imb_unweighted_test_recall -->0.864<!-- /n --> to
<!-- n:imb_balanced_test_recall -->0.964<!-- /n --> at the cost of precision
(<!-- n:imb_unweighted_test_precision -->0.890<!-- /n --> to
<!-- n:imb_balanced_test_precision -->0.730<!-- /n -->), lowers macro F1 and worsens log loss
(<!-- n:imb_unweighted_test_log_loss -->0.0669<!-- /n --> to
<!-- n:imb_balanced_test_log_loss -->0.1056<!-- /n -->) because the probabilities are no
longer calibrated. The final model is unweighted.

## Over- and underfitting

![Training and validation loss](../results/comparison/figures/loss_curves.png)

Loss curves are drawn only for the five models that produce real per-iteration histories
(boosting rounds or MLP epochs), on fold 1. For the boosting models the validation curve
is the held-out fold, used only for monitoring (the number of rounds is fixed). For the
MLPs it is a 10% trip-grouped split of the training fold, used for early stopping. In
both cases the validation trips are different trips from the training ones and happen to
be easier than average (XGBoost's fold-1 Top-1 is <!-- n:chosen_fold1_top1 -->91.4%<!-- /n -->,
against <!-- n:xgboost_cv_top1 -->87.9%<!-- /n --> over all folds), which is why the
validation loss sits below the training loss; the shape of the curves is what matters.
For the three boosting models the validation loss stops improving after the first 150 or
so rounds and does not rise by round 400. The deeper MLP's validation loss is lowest at
epoch <!-- n:mlp_deep_best_epoch -->10<!-- /n --> and early stopping ends training at epoch
<!-- n:mlp_deep_epochs -->13<!-- /n -->, keeping the epoch-10 weights.

For every model, the table below compares Top-1 on 16 training trips the final model was
fit on with CV Top-1 on held-out trips. The two columns cover different trips (16 against
all 78), so a gap of one or two points either way is within trip-to-trip variation. A
clearly positive gap shows memorisation.

<!-- table:fit_gap -->
| Model | Top-1 on 16 training trips (fit on them) | CV Top-1 (held-out trips) | Gap (pp) | Log loss, training trips | CV log loss | Student_test Top-1 |
|---|---|---|---|---|---|---|
| XGBoost | 90.3% | 87.9% | +2.4 | 0.0582 | 0.0715 | 88.3% |
| LightGBM | 90.7% | 87.8% | +2.9 | 0.0554 | 0.0724 | 88.1% |
| CatBoost | 88.9% | 87.8% | +1.1 | 0.0663 | 0.0721 | 88.0% |
| Random forest | 92.9% | 87.5% | +5.4 | 0.0480 | 0.0729 | 87.6% |
| HistGradientBoosting | 88.5% | 87.3% | +1.3 | 0.0696 | 0.0885 | 87.3% |
| MLP, 3 hidden layers | 87.0% | 87.1% | -0.1 | 0.0764 | 0.0804 | 87.7% |
| Extra trees | 86.0% | 87.0% | -1.0 | 0.0831 | 0.0843 | 86.3% |
| Decision tree | 87.5% | 86.9% | +0.6 | 0.0725 | 0.0943 | 86.7% |
| MLP, 1 hidden layer | 85.8% | 86.9% | -1.1 | 0.0842 | 0.0827 | 87.0% |
| Logistic regression | 84.7% | 86.6% | -1.9 | 0.1149 | 0.1063 | 85.9% |
| SGD (log loss) | 84.6% | 86.5% | -1.9 | 0.1159 | 0.1067 | 85.9% |
| k-nearest neighbours | 86.7% | 84.9% | +1.9 | 0.1405 | 0.1700 | 85.1% |
| Gaussian naive Bayes | 82.9% | 82.8% | +0.1 | 1.1960 | 1.2332 | 80.8% |
<!-- /table -->

Random forest has the largest gap (<!-- n:random_forest_fit_gap_pp -->+5.4<!-- /n --> pp),
which fits its fully grown trees with leaves of 5 rows; the boosting models are at 1 to
3 points, the linear models and MLPs show none. None of the models is clearly
underfitting relative to the others except naive Bayes, whose training and held-out
scores are both low.

## Families not run

Kernel SVMs and clustering were considered. Neither was run.
An RBF or polynomial SVM scales at least quadratically with the
<!-- n:train_candidate_rows -->1,820,107<!-- /n --> training rows and does not output
probabilities without an extra calibration fit; a linear SVM would be close to the
logistic regression already in the table. Clustering produces no candidate probabilities
and would need a supervised mapping from clusters to labels, which is a classifier by
another route.
