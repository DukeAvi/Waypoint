| Model | CV macro F1 | CV Top-1 | Test Top-1 [95% CI] | Test macro F1 | Test log loss | Inference ms / 1k rows | Train s | Optimisation cost |
|---|---|---|---|---|---|---|---|---|
| untuned (defaults) | 0.9278 ± 0.0280 | 87.86 ± 4.97 | 88.32 [82.1, 93.1] | 0.9305 | 0.0665 | 1.18 | 23.7 | - |
| tuned (Optuna TPE) | 0.9275 ± 0.0283 | 87.84 ± 5.02 | 88.56 [82.5, 93.1] | 0.9313 | 0.0659 | 8.44 | 111.8 | 189 min of summed trial time, 24 trials |
