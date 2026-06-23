from __future__ import annotations

from .dataset import normalize


def _content_tokens(text: str) -> set:
    return set(normalize(text).split())


def _overlap(at: set, ut: set, metric: str) -> float:
    inter = len(at & ut)
    if inter == 0:
        return 0.0
    if metric == "recall":
        return inter / len(at)
    prec, rec = inter / len(ut), inter / len(at)
    return 2 * prec * rec / (prec + rec)


def answer_overlap_labels(unit_texts, answers, threshold: float = 0.4, metric: str = "recall"):
    ans_tok = [_content_tokens(a) for a in answers if a and a.strip()]
    labels = []
    for t in unit_texts:
        ut = _content_tokens(t)
        best = max((_overlap(at, ut, metric) for at in ans_tok if at), default=0.0)
        labels.append(int(best >= threshold))
    return labels
