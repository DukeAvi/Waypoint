| Model | Family | Key configuration | Seeds | CV macro F1 | CV Top-1 | Test Top-1 [95% CI] | Test macro F1 | Test precision | Test recall | Test log loss | Route continuity | Train s | Inference ms / 1k rows |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| XGBoost | Boosting | n_estimators=400, learning_rate=0.05, max_depth=7 | 3 | 0.928 ± 0.028 | 87.9 ± 5.0 | 88.3 [82.1, 93.1] | 0.931 | 0.890 | 0.864 | 0.0665 | 92.1% | 23.7 | 1.18 |
| LightGBM | Boosting | n_estimators=400, learning_rate=0.05, num_leaves=63 | 3 | 0.927 ± 0.028 | 87.8 ± 5.0 | 88.1 [82.0, 92.9] | 0.930 | 0.887 | 0.865 | 0.0681 | 91.9% | 15.9 | 4.93 |
| CatBoost | Boosting | iterations=400, learning_rate=0.1, depth=6 | 3 | 0.927 ± 0.028 | 87.8 ± 4.9 | 88.0 [81.8, 92.7] | 0.930 | 0.889 | 0.862 | 0.0673 | 92.0% | 45.8 | 0.15 |
| Random forest | Bagging ensemble | n_estimators=100, max_depth=20, min_samples_leaf=5 | 3 | 0.927 ± 0.028 | 87.5 ± 4.9 | 87.6 [81.2, 92.3] | 0.928 | 0.886 | 0.858 | 0.0687 | 91.3% | 103.0 | 2.95 |
| HistGradientBoosting | Boosting | max_iter=300, learning_rate=0.1, max_leaf_nodes=31 | 1 | 0.925 ± 0.028 | 87.3 ± 4.9 | 87.3 [81.0, 92.0] | 0.926 | 0.874 | 0.864 | 0.0922 | 90.9% | 16.4 | 3.31 |
| MLP, 3 hidden layers | Neural network | hidden_layer_sizes=128x64x32, alpha=0.0001 | 3 | 0.921 ± 0.028 | 87.1 ± 4.9 | 87.7 [81.5, 92.5] | 0.926 | 0.888 | 0.851 | 0.0729 | 92.1% | 130.2 | 0.57 |
| Extra trees | Bagging ensemble | n_estimators=100, max_depth=20, min_samples_leaf=5 | 3 | 0.922 ± 0.027 | 87.0 ± 4.5 | 86.3 [79.3, 91.7] | 0.920 | 0.887 | 0.831 | 0.0822 | 90.4% | 39.0 | 3.06 |
| Decision tree | Tree | max_depth=12, min_samples_leaf=50 | 1 | 0.921 ± 0.030 | 86.9 ± 5.2 | 86.7 [79.4, 92.3] | 0.922 | 0.872 | 0.850 | 0.0827 | 90.3% | 23.6 | 0.09 |
| MLP, 1 hidden layer | Neural network | hidden_layer_sizes=32, alpha=0.0001 | 3 | 0.920 ± 0.027 | 86.9 ± 4.7 | 87.0 [80.3, 92.1] | 0.923 | 0.877 | 0.850 | 0.0768 | 90.8% | 29.2 | 0.14 |
| Logistic regression | Linear | C=1 | 1 | 0.906 ± 0.027 | 86.6 ± 4.5 | 85.9 [78.3, 91.6] | 0.907 | 0.836 | 0.835 | 0.0996 | 90.5% | 2.9 | 0.07 |
| SGD (log loss) | Linear (SGD) | alpha=0.0001, max_iter=30 | 3 | 0.907 ± 0.026 | 86.5 ± 4.5 | 85.9 [78.3, 91.6] | 0.908 | 0.845 | 0.829 | 0.1007 | 90.5% | 5.6 | 0.07 |
| k-nearest neighbours | Instance-based | n_neighbors=25, weights=distance | 1 | 0.900 ± 0.027 | 84.9 ± 4.5 | 85.1 [78.3, 90.7] | 0.902 | 0.863 | 0.789 | 0.1575 | 90.3% | 0.0 | 132.44 |
| Gaussian naive Bayes | Probabilistic | var_smoothing=1e-09 | 1 | 0.735 ± 0.014 | 82.8 ± 5.9 | 80.8 [75.4, 85.6] | 0.723 | 0.390 | 0.959 | 1.3604 | 89.4% | 0.3 | 0.21 |
