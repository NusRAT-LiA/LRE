from __future__ import annotations
import re
import math
from collections import Counter

FEATURE_ORDER = [
    "f_pos", "f_len_tok", "f_log_len",
    "f_num_digit", "f_has_error", "f_is_code",
    "f_rare_density", "f_caps_words",
    "f_sim_prev", "f_url_or_id",
]

_WORD = re.compile(r"[a-z0-9_]+")
_ERR = re.compile(r"\b(error|exception|traceback|failed|not found|invalid|denied)\b", re.I)
_CODE = re.compile(r"(def |import |=|\(|\)|\{|\}|\[|\]|;|print\()")
_IDURL = re.compile(r"(https?://|[a-f0-9]{8,}|\b\d{4,}\b|@\w+)")


def item_text(item) -> str:
    if isinstance(item, dict):
        return str(item.get("content", item.get("text", "")))
    if isinstance(item, (list, tuple)) and len(item) >= 2:
        return str(item[1])
    return str(item)


def _toks(text):
    return _WORD.findall(text.lower())


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def agent_features(item, idx: int, prefix, task: str = "") -> dict:
    text = item_text(item)
    toks = _toks(text)
    n_prefix = max(1, len(prefix))

    df = Counter()
    for it in prefix:
        df.update(set(_toks(item_text(it))))
    idf = {w: math.log((n_prefix + 1) / (df[w] + 1)) for w in set(toks)}
    rare_density = float(_mean([idf.get(w, 0.0) for w in toks])) if toks else 0.0

    prev_toks = set(_toks(item_text(prefix[-2]))) if len(prefix) >= 2 else set()
    cur = set(toks)
    sim_prev = (len(cur & prev_toks) / len(cur | prev_toks)) if (cur or prev_toks) else 0.0

    return dict(
        f_pos=idx / n_prefix,
        f_len_tok=float(len(toks)),
        f_log_len=math.log1p(len(toks)),
        f_num_digit=float(sum(c.isdigit() for c in text)),
        f_has_error=float(bool(_ERR.search(text))),
        f_is_code=float(bool(_CODE.search(text))),
        f_rare_density=rare_density,
        f_caps_words=float(sum(1 for w in text.split() if w[:1].isupper())),
        f_sim_prev=float(sim_prev),
        f_url_or_id=float(bool(_IDURL.search(text))),
    )


def feature_vector(item, idx: int, prefix, task: str = "") -> list:
    f = agent_features(item, idx, prefix, task)
    return [f[k] for k in FEATURE_ORDER]
