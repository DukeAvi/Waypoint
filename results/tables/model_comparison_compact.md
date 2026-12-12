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
