from __future__ import annotations
import numpy as np
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BACKENDS = ("lr", "gbt")


def _make_model(backend: str):
    if backend == "lr":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced"),
        )
    if backend == "gbt":
        return HistGradientBoostingClassifier(
            max_iter=300, max_depth=4, class_weight="balanced", random_state=0
        )
    raise ValueError(f"unknown backend {backend!r}; choose from {BACKENDS}")


class Scorer:

    def __init__(self, backend: str = "lr"):
        self.backend = backend
        self.model = _make_model(backend)

    def fit(self, X, y):
        self.model.fit(np.asarray(X, float), np.asarray(y, int))
        return self

    def score(self, X):
        return self.model.predict_proba(np.asarray(X, float))[:, 1]

    def save(self, path: str):
        joblib.dump({"backend": self.backend, "model": self.model}, path)
        return path

    @classmethod
    def load(cls, path: str) -> "Scorer":
        obj = joblib.load(path)
        if isinstance(obj, dict) and "model" in obj:
            s = cls.__new__(cls)
            s.backend, s.model = obj.get("backend", "?"), obj["model"]
            return s
        s = cls.__new__(cls)
        s.backend, s.model = "?", obj
        return s


def loto_auc(X, y, groups, backend: str = "lr"):
    X = np.asarray(X, float)
    y = np.asarray(y, int)
    groups = np.asarray(groups)
    oof = np.zeros(len(y))
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        m = _make_model(backend)
        m.fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, oof)), oof
