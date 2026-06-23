from __future__ import annotations
import argparse
import json
import os
import time

import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from . import baselines as B
from . import lre_qa
from . import costs
from .dataset import load_groups, rows_with, load_env
from .proxy_labels import answer_overlap_labels

BUDGETS = (0.10, 0.20, 0.40)
RECALL_TARGETS = (0.5, 0.8, 0.9)
RECALL_TARGET = 0.8
SELFSUP_METRIC, SELFSUP_THRESHOLD = "recall", 0.4
THROUGHPUT_CAP = 1000


def _has_cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def measure_throughput(rows, gq, dense_models, llmlingua, tag_fn, cap=THROUGHPUT_CAP):
    sample = rows[:cap]
    st = [r.text for r in sample]
    allt = [r.text for r in rows]
    y = np.array([r.label for r in rows], dtype=int)

    def ups(fn):
        try:
            fn()
            t = time.perf_counter(); fn()
            return len(sample) / max(1e-9, time.perf_counter() - t)
        except Exception:
            return None

    tp = {}
    for nm in ("recency", "memorybank", "content_salience"):
        tp[nm] = ups(lambda nm=nm: B.baseline_scores(sample, nm, gq))

    vec = TfidfVectorizer(stop_words="english", min_df=1, max_features=10000).fit(allt)
    Xc_all = vec.transform(allt)
    lr_c = LogisticRegression(max_iter=1000, class_weight="balanced").fit(Xc_all, y)
    traj_all, traj_s = lre_qa._traj_matrix(rows), lre_qa._traj_matrix(sample)
    sc = StandardScaler().fit(traj_all)
    lr_f = LogisticRegression(max_iter=1000, class_weight="balanced").fit(
        hstack([Xc_all, csr_matrix(sc.transform(traj_all))]).tocsr(), y)
    tp["lre_content"] = ups(lambda: lr_c.predict_proba(vec.transform(st)))
    f = ups(lambda: lr_f.predict_proba(
        hstack([vec.transform(st), csr_matrix(sc.transform(traj_s))]).tocsr()))
    tp["lre_supervised"] = tp["lre_self_sup"] = f

    for dm in dense_models:
        emb = B._st_embedder(dm)
        sp = ups(lambda emb=emb: B.dense_scores(sample, gq, embed=emb))
        tp[f"dense_salience_{tag_fn(dm)}"] = tp[f"dense_query_{tag_fn(dm)}"] = sp
    if llmlingua:
        comp = B.llmlingua_compressor()
        tp["llmlingua"] = ups(lambda: B.llmlingua_scores(sample, comp=comp))
    return tp


def evaluate(dataset="locomo", max_items=None, dense=None, llmlingua=False, no_dedup=False,
             lme_path=None, locomo_path=None, cv_splits=None):
    dedup = not no_dedup
    if cv_splits is None and dataset != "locomo":
        cv_splits = 5
    rows_gold, groups = load_groups(dataset, max_items, locomo_path, lme_path)
    rows = rows_gold
    gq = {g["group"]: g["questions"] for g in groups}
    rows_selfsup = rows_with(groups, lambda txt, ans: answer_overlap_labels(
        txt, ans, SELFSUP_THRESHOLD, SELFSUP_METRIC))

    n_groups = len(groups)
    pos = float(np.mean([r.label for r in rows]))
    print(f"{dataset}: {len(rows)} units across {n_groups} groups, gold rate {pos:.3f} | "
          f"eval: {'grouped %d-fold' % cv_splits if cv_splits else 'leave-one-group-out'}")
    n_overlap, n_shared = lre_qa.cross_group_overlap(rows)
    print(f"cross-group duplicate units: {n_overlap} rows / {n_shared} distinct texts  "
          f"| learned-scorer dedup guard: {'ON (leak-free)' if dedup else 'OFF'}\n")

    removed = {}

    def _lre(rows_src, fuse, key):
        s, r = lre_qa.lre_scores(rows_src, fuse=fuse, dedup=dedup, cv_splits=cv_splits)
        removed[key] = r
        return s

    methods = {
        "recency":          lambda: B.baseline_scores(rows, "recency"),
        "memorybank":       lambda: B.baseline_scores(rows, "memorybank"),
        "content_salience": lambda: B.baseline_scores(rows, "content_salience", gq),
        "lre_content":      lambda: _lre(rows_gold, False, "lre_content"),
        "lre_supervised":   lambda: _lre(rows_gold, True, "lre_supervised"),
        "lre_self_sup":     lambda: _lre(rows_selfsup, True, "lre_self_sup"),
    }
    dense_models = [m for m in (dense.split(",") if isinstance(dense, str) else (dense or []))
                    if m.strip()]

    def _tag(m):
        return m.split("/")[-1].replace("-en-v1.5", "")

    for dm in dense_models:
        methods[f"dense_salience_{_tag(dm)}"] = (lambda dm=dm: B.dense_scores(rows, gq, model=dm))
    if llmlingua:
        methods["llmlingua"] = lambda: B.llmlingua_scores(rows)

    references = {}
    for dm in dense_models:
        references[f"dense_query_{_tag(dm)}"] = (
            lambda dm=dm: B.dense_scores(rows, gq, model=dm, query_aware=True))

    avg_tokens = float(np.mean([len(r.text.split()) for r in rows]))

    def _run(block):
        out = {}
        for name, fn in block.items():
            try:
                scores = fn()
            except Exception as e:
                print(f"{name:>22} | SKIPPED ({repr(e)[:70]})")
                continue
            auc, n = lre_qa.per_group_auc(rows, scores)
            rec = lre_qa.recall_at_budget(rows, scores, BUDGETS)
            bud = lre_qa.budget_at_recall(rows, scores, RECALL_TARGETS)
            cost = costs.method_cost(name, avg_tokens)
            out[name] = {"auc": auc, "n_groups": n, "recall": rec,
                         "budget_at_recall": bud, "cost": cost}
            print(f"{name:>22} | {auc:>6.3f} | " + " | ".join(f"{rec[b]:>6.1%}" for b in BUDGETS)
                  + f"  | {cost['neural_calls_per_unit']} fwd/unit")
        return out

    hdr = f"{'':>22} | {'AUC':>6} | " + " | ".join(f"rec@{int(b*100)}%" for b in BUDGETS)
    print("DEPLOYABLE methods (query-blind):")
    print(hdr + "\n" + "-" * 62)
    method_results = _run(methods)
    reference_results = {}
    if references:
        print("\nREFERENCES (query-aware, NOT deployable -- upper bound / difficulty probe, not a peer):")
        print("-" * 62)
        reference_results = _run(references)

    tput = measure_throughput(rows, gq, dense_models, llmlingua, _tag)
    import platform
    device = "cuda" if _has_cuda() else platform.machine() + "-cpu"
    print(f"\nmeasured inference throughput (units/sec on {device}, n={min(len(rows), THROUGHPUT_CAP)}):")
    for blk in (method_results, reference_results):
        for nm, m in blk.items():
            if tput.get(nm) is not None:
                m["cost"]["units_per_sec"] = round(tput[nm], 1)
    for nm in [*method_results, *reference_results]:
        if tput.get(nm) is not None:
            print(f"  {nm:>22} | {tput[nm]:>10.1f} units/sec")

    rt = RECALL_TARGET
    savings = {}
    rec_bud = method_results.get("recency", {}).get("budget_at_recall", {}).get(rt)
    if rec_bud:
        print(f"\nIso-accuracy budget to reach {int(rt*100)}% gold recall (lower = fewer units kept):")
        for name, m in method_results.items():
            b = m["budget_at_recall"][rt]
            sv = (rec_bud - b) / rec_bud
            savings[name] = {"budget": b, "units_saved_vs_recency": sv}
            print(f"  {name:>22} | keep {b:>6.1%} of units | saves {sv:>+6.1%} vs recency")

    return {"dataset": dataset, "n_units": len(rows), "n_groups": n_groups,
            "positive_rate": pos, "budgets": list(BUDGETS), "recall_targets": list(RECALL_TARGETS),
            "avg_tokens_per_unit": round(avg_tokens, 1), "throughput_device": device,
            "dedup": dedup, "cross_group_overlap_rows": n_overlap, "leaked_rows_removed": removed,
            "iso_recall_target": rt, "budget_saving_vs_recency": savings,
            "methods": method_results, "references": reference_results}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["locomo", "longmemeval"], default="locomo")
    ap.add_argument("--max_items", type=int, default=None,
                    help="LongMemEval: cap questions (each is its own haystack) for a quick run")
    ap.add_argument("--dense", default=None, help="dense encoder for dense_salience (deployable) +"
                    " dense_query (reference), e.g. BAAI/bge-small-en-v1.5; off by default (heavy)")
    ap.add_argument("--llmlingua", action="store_true",
                    help="add the LLMLingua-2 deployable baseline (heavy; GPU via Modal)")
    ap.add_argument("--no_dedup", action="store_true",
                    help="LongMemEval: DISABLE the leak-free dedup guard (for the leakage ablation)")
    ap.add_argument("--out", default=None,
                    help="default: results/summaries/conv_qa_auc_<dataset>.json")
    args = ap.parse_args()

    load_env()
    out = args.out or f"results/summaries/conv_qa_auc_{args.dataset}.json"
    summary = evaluate(dataset=args.dataset, max_items=args.max_items, dense=args.dense,
                       llmlingua=args.llmlingua, no_dedup=args.no_dedup)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
