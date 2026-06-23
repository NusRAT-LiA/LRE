from __future__ import annotations
import json
import math
import os
import re
from dataclasses import dataclass, field

from lre import evidence_labels

_RAW = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                    "data", "raw")
LOCOMO_PATH = os.path.join(_RAW, "locomo10.json")
LONGMEMEVAL_PATH = os.path.join(_RAW, "longmemeval_s.json")


def load_env(path: str = ".env"):
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k, v.strip())


@dataclass
class Row:
    text: str
    label: int
    group: str
    key: str
    traj: dict = field(default_factory=dict)


def _traj_features(text: str, idx: int, n: int, extra: dict) -> dict:
    toks = text.split()
    return dict(
        f_pos=idx / max(1, n),
        f_recency=1.0 / (1 + (n - 1 - idx)),
        f_log_len=math.log1p(len(toks)),
        f_num_digit=float(sum(c.isdigit() for c in text)),
        f_has_q=float("?" in text),
        f_caps_words=float(sum(1 for w in toks if w[:1].isupper())),
        **extra,
    )


@dataclass
class Turn:
    dia_id: str
    speaker: str
    text: str
    session_num: int
    date_time: str
    abs_step: int


@dataclass
class QuestionContext:
    conv_id: int
    qa_idx: int
    question: str
    gold_answer: str
    category: int
    evidence_dia_ids: set
    turns: list
    full_context: str


def load_locomo(path: str = LOCOMO_PATH, drop_adversarial: bool = True) -> list:
    with open(path) as f:
        samples = json.load(f)
    out = []
    for conv_id, sample in enumerate(samples):
        conv = sample["conversation"]
        if isinstance(conv, str):
            conv = json.loads(conv)
        session_keys = sorted(
            [k for k in conv if k.startswith("session_") and not k.endswith("_date_time")],
            key=lambda k: int(k.split("_")[1]))
        turns, abs_step = [], 0
        for sk in session_keys:
            session_num = int(sk.split("_")[1])
            date_time = conv.get(f"{sk}_date_time", "")
            for td in conv[sk] if isinstance(conv[sk], list) else []:
                if not isinstance(td, dict):
                    continue
                text = td.get("text", "")
                if not text and td.get("blip_caption"):
                    text = f"[image: {td['blip_caption']}]"
                if not text:
                    continue
                turns.append(Turn(td.get("dia_id", f"D{session_num}:?"), td.get("speaker", ""),
                                  text, session_num, date_time, abs_step))
                abs_step += 1
        if not turns:
            continue
        lines, cur = [], None
        for t in turns:
            if t.session_num != cur:
                lines.append(f"\n=== Session {t.session_num} ({t.date_time}) ===")
                cur = t.session_num
            lines.append(f"[{t.dia_id}] {t.speaker}: {t.text}")
        full_context = "\n".join(lines)

        qa_list = sample.get("qa", [])
        if isinstance(qa_list, str):
            qa_list = json.loads(qa_list)
        for qa_idx, qa in enumerate(qa_list):
            if not isinstance(qa, dict):
                continue
            cat = int(qa.get("category", 0))
            if drop_adversarial and cat == 5:
                continue
            question = str(qa.get("question", "")).strip()
            answer_raw = qa.get("answer", None)
            if answer_raw is None:
                continue
            gold_answer = str(answer_raw).strip()
            if not question or not gold_answer:
                continue
            evidence = qa.get("evidence", []) or []
            if not isinstance(evidence, list):
                evidence = []
            out.append(QuestionContext(conv_id, qa_idx, question, gold_answer, cat,
                                       set(str(e) for e in evidence), turns, full_context))
    return out


def conv_groups(qcs):
    g = {}
    for qc in qcs:
        g.setdefault(qc.conv_id, []).append(qc)
    return g


def iter_longmemeval(path: str = LONGMEMEVAL_PATH, max_items: int | None = None):
    try:
        import ijson
    except ImportError:
        with open(path) as f:
            items = json.load(f)
        yield from (items[:max_items] if max_items else items)
        return
    with open(path, "rb") as f:
        for i, q in enumerate(ijson.items(f, "item")):
            if max_items is not None and i >= max_items:
                break
            yield q


def _session_text(sess) -> str:
    return "\n".join(f"{t.get('role', '')}: {t.get('content', t.get('text', ''))}"
                     for t in sess if isinstance(t, dict))


@dataclass
class LMEItem:
    qid: str
    question: str
    answer: str
    gold_ids: set
    sessions: list
    question_type: str = ""


def longmemeval_qa_items(path: str = LONGMEMEVAL_PATH, max_items: int | None = None) -> list:
    items = []
    for q in iter_longmemeval(path, max_items):
        qid = str(q["question_id"])
        sessions = q.get("haystack_sessions", [])
        sids = [str(s) for s in (q.get("haystack_session_ids")
                                 or [f"{qid}:{i}" for i in range(len(sessions))])]
        gold = set(q.get("answer_session_ids", []) or [])
        labels = evidence_labels(sids, [gold])
        if not (0 < sum(labels) < len(labels)):
            continue
        items.append(LMEItem(
            qid=qid, question=q.get("question", ""), answer=str(q.get("answer", "")),
            gold_ids={s for s, lab in zip(sids, labels) if lab},
            sessions=[(s, _session_text(sess)) for s, sess in zip(sids, sessions)],
            question_type=str(q.get("question_type", ""))))
    return items


def load_groups(dataset, max_items=None, locomo_path=None, lme_path=None):
    rows_gold, groups = [], []
    if dataset == "locomo":
        for cid, members in conv_groups(load_locomo(locomo_path or LOCOMO_PATH)).items():
            turns = members[0].turns
            texts = [t.text for t in turns]
            gold_set = set().union(*[m.evidence_dia_ids for m in members])
            gold_set = {e for e in gold_set if any(t.dia_id == e for t in turns)}
            gold = evidence_labels([t.dia_id for t in turns], [gold_set])
            if not (0 < sum(gold) < len(gold)):
                continue
            n = len(turns)
            trajs = [_traj_features(t.text, i, n, {"f_session": t.session_num})
                     for i, t in enumerate(turns)]
            keys = [t.dia_id for t in turns]
            groups.append(dict(group=str(cid), keys=keys, texts=texts, trajs=trajs,
                               questions=[m.question for m in members],
                               answers=[m.gold_answer for m in members], gold=gold))
            rows_gold += [Row(tx, gl, str(cid), k, tr)
                          for tx, gl, k, tr in zip(texts, gold, keys, trajs)]
    else:
        for it in longmemeval_qa_items(lme_path or LONGMEMEVAL_PATH, max_items=max_items):
            texts = [t for _, t in it.sessions]
            sids = [s for s, _ in it.sessions]
            gold = evidence_labels(sids, [it.gold_ids])
            if not (0 < sum(gold) < len(gold)):
                continue
            n = len(texts)
            trajs = [_traj_features(t, i, n, {}) for i, t in enumerate(texts)]
            groups.append(dict(group=it.qid, keys=sids, texts=texts, trajs=trajs,
                               questions=[it.question], answers=[it.answer], gold=gold))
            rows_gold += [Row(tx, gl, it.qid, k, tr)
                          for tx, gl, k, tr in zip(texts, gold, sids, trajs)]
    return rows_gold, groups


def rows_with(groups, label_fn):
    rows = []
    for gd in groups:
        labs = label_fn(gd["texts"], gd["answers"])
        rows += [Row(tx, lb, gd["group"], k, tr)
                 for tx, lb, k, tr in zip(gd["texts"], labs, gd["keys"], gd["trajs"])]
    return rows


_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = re.compile(r"[^\w\s]")


def normalize(text: str) -> str:
    text = _ARTICLES.sub(" ", text.lower())
    text = _PUNCT.sub("", text)
    return " ".join(text.split())


def token_f1(pred: str, gold: str) -> float:
    from collections import Counter
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return 0.0
    cp, cg = Counter(p), Counter(g)
    overlap = sum((cp & cg).values())
    if overlap == 0:
        return 0.0
    prec, rec = overlap / len(p), overlap / len(g)
    return 2 * prec * rec / (prec + rec)


def build_qa_prompt(context: str, question: str) -> str:
    return ("You are answering a question based on a long conversation between two speakers.\n\n"
            f"Conversation:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer concisely (one sentence or less):")
