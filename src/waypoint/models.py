"""Model zoo for the candidate classifier.

Every model is a scikit-learn compatible estimator with ``predict_proba``.
Models that need scaled inputs wrap a StandardScaler in a Pipeline, so the
scaler is fitted inside each training fold only.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


class EpochMLP(BaseEstimator, ClassifierMixin):
    """scikit-learn MLP trained epoch by epoch with a trip-grouped validation split.

    Records real per-epoch training and validation log loss in ``history_``
    and keeps the weights of the best validation epoch (early stopping).
    """

    def __init__(
        self,
        hidden_layer_sizes: tuple[int, ...] = (32,),
        alpha: float = 1e-4,
        learning_rate_init: float = 1e-3,
        batch_size: int = 2048,
        max_epochs: int = 25,
        patience: int = 4,
        val_fraction: float = 0.1,
        random_state: int = 0,
    ) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None) -> EpochMLP:
        from sklearn.metrics import log_loss

        rng_groups = groups if groups is not None else np.arange(len(y)) // 1000
        split = GroupShuffleSplit(
            n_splits=1, test_size=self.val_fraction, random_state=self.random_state
        )
        tr, va = next(split.split(X, y, rng_groups))
        self.classes_ = np.array([0, 1])
        net = MLPClassifier(
            hidden_layer_sizes=self.hidden_layer_sizes,
            alpha=self.alpha,
            learning_rate_init=self.learning_rate_init,
            batch_size=self.batch_size,
            random_state=self.random_state,
            shuffle=True,
        )
        # Training loss is measured on a fixed subsample: a full pass per epoch would
        # cost as much as the epoch itself on 1.5M rows.
        rng = np.random.default_rng(self.random_state)
        tr_eval = tr if tr.size <= 200_000 else rng.choice(tr, 200_000, replace=False)
        best, best_state, wait = np.inf, None, 0
        self.history_: list[dict[str, float]] = []
        for epoch in range(1, self.max_epochs + 1):
            net.partial_fit(X[tr], y[tr], classes=self.classes_)
            tr_loss = log_loss(y[tr_eval], net.predict_proba(X[tr_eval])[:, 1], labels=[0, 1])
            va_loss = log_loss(y[va], net.predict_proba(X[va])[:, 1], labels=[0, 1])
            self.history_.append(
                {"epoch": epoch, "train_log_loss": tr_loss, "val_log_loss": va_loss}
            )
            if va_loss < best - 1e-5:
                best, wait = va_loss, 0
                best_state = ([w.copy() for w in net.coefs_], [b.copy() for b in net.intercepts_])
            else:
                wait += 1
                if wait >= self.patience:
                    break
        assert best_state is not None
        net.coefs_, net.intercepts_ = best_state
        self.best_epoch_ = int(np.argmin([h["val_log_loss"] for h in self.history_]) + 1)
        self.net_ = net
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.net_.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str
    build: Callable[[int, dict[str, Any]], Any]
    defaults: dict[str, Any]
    stochastic: bool
    accepts_groups: bool = False
    note: str = ""

    def make(self, seed: int, overrides: dict[str, Any] | None = None) -> Any:
        return self.build(seed, {**self.defaults, **(overrides or {})})


def _scaled(est: Any) -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("model", est)])


def _lightgbm(seed: int, p: dict[str, Any]) -> Any:
    from lightgbm import LGBMClassifier

    return LGBMClassifier(**{"random_state": seed, "n_jobs": -1, "verbose": -1, **p})


def _xgboost(seed: int, p: dict[str, Any]) -> Any:
    from xgboost import XGBClassifier

    return XGBClassifier(
        **{
            "random_state": seed,
            "n_jobs": -1,
            "tree_method": "hist",
            "eval_metric": "logloss",
            **p,
        }
    )


def _catboost(seed: int, p: dict[str, Any]) -> Any:
    from catboost import CatBoostClassifier

    return CatBoostClassifier(
        **{
            "random_seed": seed,
            "thread_count": -1,
            "verbose": 0,
            "allow_writing_files": False,
            **p,
        }
    )


MODELS: dict[str, ModelSpec] = {
    spec.name: spec
    for spec in [
        ModelSpec(
            "logistic",
            "Linear",
            lambda s, p: _scaled(LogisticRegression(random_state=s, **p)),
            {"C": 1.0, "max_iter": 1000},
            stochastic=False,
        ),
        ModelSpec(
            "gaussian_nb",
            "Probabilistic",
            lambda s, p: GaussianNB(**p),
            {"var_smoothing": 1e-9},
            stochastic=False,
        ),
        ModelSpec(
            "sgd",
            "Linear (SGD)",
            lambda s, p: _scaled(SGDClassifier(loss="log_loss", random_state=s, **p)),
            {"alpha": 1e-4, "max_iter": 30, "tol": 1e-4},
            stochastic=True,
        ),
        ModelSpec(
            "knn",
            "Instance-based",
            lambda s, p: _scaled(KNeighborsClassifier(n_jobs=-1, **p)),
            {"n_neighbors": 25, "weights": "distance"},
            stochastic=False,
            note="fitted on a seeded random subsample of training rows (memory and query time)",
        ),
        ModelSpec(
            "decision_tree",
            "Tree",
            lambda s, p: DecisionTreeClassifier(random_state=s, **p),
            {"max_depth": 12, "min_samples_leaf": 50},
            stochastic=False,
        ),
        ModelSpec(
            "random_forest",
            "Bagging ensemble",
            lambda s, p: RandomForestClassifier(**{"random_state": s, "n_jobs": -1, **p}),
            {"n_estimators": 100, "max_depth": 20, "min_samples_leaf": 5, "max_features": "sqrt"},
            stochastic=True,
        ),
        ModelSpec(
            "extra_trees",
            "Bagging ensemble",
            lambda s, p: ExtraTreesClassifier(**{"random_state": s, "n_jobs": -1, **p}),
            {"n_estimators": 100, "max_depth": 20, "min_samples_leaf": 5, "max_features": "sqrt"},
            stochastic=True,
        ),
        ModelSpec(
            "hist_gb",
            "Boosting",
            lambda s, p: HistGradientBoostingClassifier(random_state=s, **p),
            {"max_iter": 300, "learning_rate": 0.1, "max_leaf_nodes": 31, "early_stopping": False},
            stochastic=False,
        ),
        ModelSpec(
            "lightgbm",
            "Boosting",
            _lightgbm,
            {
                "n_estimators": 400,
                "learning_rate": 0.05,
                "num_leaves": 63,
                "subsample": 0.8,
                "subsample_freq": 1,
                "colsample_bytree": 0.8,
            },
            stochastic=True,
        ),
        ModelSpec(
            "xgboost",
            "Boosting",
            _xgboost,
            {
                "n_estimators": 400,
                "learning_rate": 0.05,
                "max_depth": 7,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
            },
            stochastic=True,
        ),
        ModelSpec(
            "catboost",
            "Boosting",
            _catboost,
            {"iterations": 400, "learning_rate": 0.1, "depth": 6},
            stochastic=True,
        ),
        ModelSpec(
            "mlp_shallow",
            "Neural network",
            lambda s, p: _scaled(EpochMLP(random_state=s, **p)),
            {"hidden_layer_sizes": (32,), "alpha": 1e-4, "max_epochs": 25, "patience": 3},
            stochastic=True,
            accepts_groups=True,
        ),
        ModelSpec(
            "mlp_deep",
            "Neural network",
            lambda s, p: _scaled(EpochMLP(random_state=s, **p)),
            {"hidden_layer_sizes": (128, 64, 32), "alpha": 1e-4, "max_epochs": 25, "patience": 3},
            stochastic=True,
            accepts_groups=True,
        ),
    ]
}


def get_spec(name: str) -> ModelSpec:
    if name not in MODELS:
        raise KeyError(f"Unknown model {name!r}; choose from {sorted(MODELS)}")
    return MODELS[name]


def fit_model(
    spec: ModelSpec,
    est: Any,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    eval_set: tuple | None = None,
) -> Any:
    """Fit with the extra arguments each family understands."""
    if spec.accepts_groups:
        return est.fit(X, y, model__groups=groups)
    if eval_set is not None and spec.name == "lightgbm":
        return est.fit(X, y, eval_set=[(X, y), eval_set], eval_names=["train", "valid"])
    if eval_set is not None and spec.name == "xgboost":
        return est.fit(X, y, eval_set=[(X, y), eval_set], verbose=False)
    if eval_set is not None and spec.name == "catboost":
        return est.fit(X, y, eval_set=eval_set, metric_period=1)
    return est.fit(X, y)


def iteration_history(spec: ModelSpec, est: Any) -> list[dict[str, float]] | None:
    """Real per-iteration training/validation log loss, where the model records it."""
    if spec.name == "lightgbm":
        r = est.evals_result_
        return [
            {"epoch": i + 1, "train_log_loss": a, "val_log_loss": b}
            for i, (a, b) in enumerate(
                zip(r["train"]["binary_logloss"], r["valid"]["binary_logloss"], strict=True)
            )
        ]
    if spec.name == "xgboost":
        r = est.evals_result()
        return [
            {"epoch": i + 1, "train_log_loss": a, "val_log_loss": b}
            for i, (a, b) in enumerate(
                zip(r["validation_0"]["logloss"], r["validation_1"]["logloss"], strict=True)
            )
        ]
    if spec.name == "catboost":
        r = est.get_evals_result()
        return [
            {"epoch": i + 1, "train_log_loss": a, "val_log_loss": b}
            for i, (a, b) in enumerate(
                zip(r["learn"]["Logloss"], r["validation"]["Logloss"], strict=True)
            )
        ]
    if spec.accepts_groups:
        return list(est.named_steps["model"].history_)
    return None
