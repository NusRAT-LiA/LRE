from __future__ import annotations
import numpy as np

from .features import feature_vector, item_text
from .scorer import Scorer


class LRESelector:
    def __init__(self, scorer=None, tokenizer=None, value_density: bool = True):
        if isinstance(scorer, str):
            scorer = Scorer.load(scorer) if scorer else None
        self.scorer = scorer
        self.tokenizer = tokenizer
        self.value_density = value_density

    def _ntok(self, item) -> int:
        text = item_text(item)
        if self.tokenizer is not None:
            try:
                return len(self.tokenizer.encode(text))
            except Exception:
                pass
        return max(1, len(text) // 4)

    def select(self, items, budget: int, preserve_last_k: int = 5, task: str = ""):
        if preserve_last_k > 0 and len(items) > preserve_last_k:
            older, tail = items[:-preserve_last_k], items[-preserve_last_k:]
        elif preserve_last_k > 0:
            older, tail = [], list(items)
        else:
            older, tail = list(items), []
        return self.select_turns(older, task, budget) + tail

    def select_turns(self, messages, task: str, token_budget: int):
        n = len(messages)
        if n == 0:
            return []
        pairs, i = [], 0
        while i < n:
            pairs.append((i, i + 1) if i + 1 < n else (i,))
            i += 2 if i + 1 < n else 1
        pair_items = [{
            "role": (messages[g[0]].get("role", "") if isinstance(messages[g[0]], dict) else ""),
            "content": " ".join(item_text(messages[j]) for j in g),
        } for g in pairs]

        if self.scorer is None:
            scores = list(range(len(pairs)))
        else:
            rows = [feature_vector(pair_items[k], idx=k, prefix=pair_items[: k + 1], task=task)
                    for k in range(len(pairs))]
            score_fn = self.scorer.score if isinstance(self.scorer, Scorer) else (
                lambda X: self.scorer.predict_proba(X)[:, 1])
            scores = score_fn(np.asarray(rows, dtype=float))

        costs = [sum(self._ntok(messages[j]) for j in g) for g in pairs]
        rank = (lambda j: scores[j] / max(1, costs[j])) if self.value_density else (lambda j: scores[j])
        keep, used = set(), 0
        for k in sorted(range(len(pairs)), key=rank, reverse=True):
            if used + costs[k] > token_budget:
                continue
            keep.add(k)
            used += costs[k]

        out = []
        for k, g in enumerate(pairs):
            if k in keep:
                out.extend(messages[j] for j in g)
        return out
