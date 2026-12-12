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
