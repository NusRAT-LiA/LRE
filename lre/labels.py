from __future__ import annotations
import os
import json
import glob
import re

from .features import feature_vector

_ID = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]{3,}|\b\d{3,}\b")


def evidence_labels(turn_ids, gold_evidence_sets):
    gold = set().union(*gold_evidence_sets) if gold_evidence_sets else set()
    return [int(t in gold) for t in turn_ids]


def step_text(step) -> str:
    if isinstance(step, dict):
        return f"{step.get('action', '')}\n{step.get('output', '')}"
    return str(step)


def _ids(text):
    return set(m.group(0).lower() for m in _ID.finditer(text))


def quotation_labels(steps, min_breadth: int = 3):
    n = len(steps)
    ids_per_step = [_ids(step_text(s)) for s in steps]
    seen_before = set()
    labels = []
    for i in range(n):
        own = ids_per_step[i] - seen_before
        best = 0
        for tok in own:
            cnt = 0
            for j in range(i + 1, n):
                if tok in ids_per_step[j]:
                    cnt += 1
                    if cnt >= min_breadth:
                        break
            best = max(best, cnt)
            if best >= min_breadth:
                break
        labels.append(int(best >= min_breadth))
        seen_before |= ids_per_step[i]
    return labels


def load_trajectory(task_dir: str):
    p = os.path.join(task_dir, "appworld_trajectory.json")
    if os.path.exists(p):
        with open(p) as f:
            d = json.load(f)
        traj = d.get("trajectory", d) if isinstance(d, dict) else d
        return traj if isinstance(traj, list) else []
    return []


def _pair_item(step):
    return {"role": "assistant", "content": step_text(step)}


def build_rows(outputs_split_dir: str, task: str = "", min_breadth: int = 3):
    X, y, groups = [], [], []
    for task_dir in sorted(glob.glob(os.path.join(outputs_split_dir, "task_*"))):
        steps = load_trajectory(task_dir)
        if not steps:
            continue
        labels = quotation_labels(steps, min_breadth=min_breadth)
        pair_items = [_pair_item(s) for s in steps]
        tid = os.path.basename(task_dir)
        for i in range(len(steps)):
            X.append(feature_vector(pair_items[i], idx=i, prefix=pair_items[: i + 1], task=task))
            y.append(labels[i])
            groups.append(tid)
    return X, y, groups
