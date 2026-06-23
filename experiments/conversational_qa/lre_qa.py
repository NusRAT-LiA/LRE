from __future__ import annotations
import hashlib

import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut, GroupKFold
from sklearn.preprocessing import StandardScaler

TRAJ_KEYS = ["f_pos", "f_recency", "f_log_len", "f_num_digit", "f_has_q", "f_caps_words"]


def _traj_matrix(rows):
    return np.array([[float(r.traj.get(k, 0.0)) for k in TRAJ_KEYS] for r in rows], dtype=float)


def _text_hashes(rows):
    return np.array([hashlib.md5(r.text.encode("utf-8")).hexdigest() for r in rows])


def cross_group_overlap(rows):
    h = _text_hashes(rows)
    groups = np.array([r.group for r in rows])
    by_hash = {}
    for hh, g in zip(h, groups):
        by_hash.setdefault(hh, set()).add(g)
    shared = {hh for hh, gs in by_hash.items() if len(gs) > 1}
    return int(np.isin(h, list(shared)).sum()), len(shared)


def lre_scores(rows, fuse: bool = False, max_features: int = 10000, seed: int = 0,
               dedup: bool = False, cv_splits: int | None = None):
    texts = np.array([r.text for r in rows], dtype=object)
    y = np.array([r.label for r in rows], dtype=int)
    groups = np.array([r.group for r in rows])
    traj = _traj_matrix(rows) if fuse else None
    hashes = _text_hashes(rows) if dedup else None

    splitter = (GroupKFold(n_splits=min(cv_splits, len(set(groups)))) if cv_splits
                else LeaveOneGroupOut())
    scores = np.zeros(len(rows))
    removed = 0
    for tr, te in splitter.split(texts, y, groups):
        if dedup:
            leaked = np.isin(hashes[tr], hashes[te])
            removed += int(leaked.sum())
            tr = tr[~leaked]
        if len(np.unique(y[tr])) < 2:
            scores[te] = float(np.mean(y[tr])) if len(tr) else 0.5
            continue
        vec = TfidfVectorizer(stop_words="english", min_df=1, max_features=max_features)
        Xtr = vec.fit_transform(texts[tr])
        Xte = vec.transform(texts[te])
        if fuse:
            sc = StandardScaler().fit(traj[tr])
            Xtr = hstack([Xtr, csr_matrix(sc.transform(traj[tr]))]).tocsr()
            Xte = hstack([Xte, csr_matrix(sc.transform(traj[te]))]).tocsr()
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
        clf.fit(Xtr, y[tr])
        scores[te] = clf.predict_proba(Xte)[:, 1]
    return scores, removed


def per_group_auc(rows, scores):
    from sklearn.metrics import roc_auc_score
    y = np.array([r.label for r in rows], dtype=int)
    groups = np.array([r.group for r in rows])
    aucs = []
    for g in np.unique(groups):
        m = groups == g
        if 0 < y[m].sum() < m.sum():
            aucs.append(roc_auc_score(y[m], scores[m]))
    return float(np.mean(aucs)) if aucs else float("nan"), len(aucs)


def recall_at_budget(rows, scores, budgets=(0.10, 0.20, 0.40)):
    import math
    y = np.array([r.label for r in rows], dtype=int)
    groups = np.array([r.group for r in rows])
    out = {b: [] for b in budgets}
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        gold = idx[y[idx] == 1]
        if len(gold) == 0:
            continue
        order = idx[np.argsort(-scores[idx])]
        for b in budgets:
            k = max(1, math.ceil(b * len(idx)))
            kept = set(order[:k])
            out[b].append(len(kept & set(gold)) / len(gold))
    return {b: float(np.mean(v)) if v else float("nan") for b, v in out.items()}


def budget_at_recall(rows, scores, targets=(0.5, 0.8, 0.9)):
    y = np.array([r.label for r in rows], dtype=int)
    groups = np.array([r.group for r in rows])
    out = {t: [] for t in targets}
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        gold = set(idx[y[idx] == 1].tolist())
        if not gold:
            continue
        order = idx[np.argsort(-scores[idx])]
        n, G, captured = len(idx), len(gold), 0
        hit = {t: None for t in targets}
        for rank, i in enumerate(order, start=1):
            if i in gold:
                captured += 1
            rec = captured / G
            for t in targets:
                if hit[t] is None and rec >= t:
                    hit[t] = rank / n
        for t in targets:
            out[t].append(hit[t] if hit[t] is not None else 1.0)
    return {t: float(np.mean(v)) if v else float("nan") for t, v in out.items()}
