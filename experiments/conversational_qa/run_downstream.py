from __future__ import annotations
import argparse
import json
import math
import os
import random
import time

import numpy as np

from . import baselines as B
from . import lre_qa
from .dataset import (load_groups, rows_with, load_locomo, longmemeval_qa_items, build_qa_prompt,
                      token_f1, load_env, LOCOMO_PATH, LONGMEMEVAL_PATH)
from .proxy_labels import answer_overlap_labels

DEFAULT_CONDITIONS = ["full", "recency", "content_salience", "lre_supervised", "lre_self_sup"]
POLICY_CONDS = {"recency", "content_salience", "lre_supervised", "lre_self_sup"}
SELFSUP_METRIC, SELFSUP_THRESHOLD = "recall", 0.4


class OpenRouterClient:
    def __init__(self, model: str, max_retries: int = 4):
        from openai import OpenAI
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("set OPENROUTER_API_KEY (in .env)")
        self.client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key)
        self.model, self.max_retries = model, max_retries

    def chat(self, prompt: str, max_tokens: int = 256) -> str:
        last = None
        for attempt in range(self.max_retries):
            try:
                r = self.client.chat.completions.create(
                    model=self.model, messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_tokens, temperature=0.0)
                return (r.choices[0].message.content or "").strip()
            except Exception as e:
                last = e
                time.sleep(min(30, 2 ** attempt))
        raise RuntimeError(f"OpenRouter failed: {last}")


def llm_judge(judge, question: str, gold: str, pred: str) -> float:
    prompt = ("You are grading a model's answer against the reference answer.\n"
              f"Question: {question}\nReference answer: {gold}\nModel answer: {pred}\n\n"
              "Is the model answer correct and consistent with the reference? "
              "Reply with exactly one word: CORRECT or INCORRECT.")
    v = judge.chat(prompt, max_tokens=6).strip().upper()
    if "INCORRECT" in v:
        return 0.0
    return 1.0 if "CORRECT" in v else 0.0


def _approx_tokens(text: str) -> int:
    return len(text) // 4


def _load(dataset, max_items, locomo_path, lme_path):
    rows_gold, groups = load_groups(dataset, max_items, locomo_path, lme_path)
    gmap = {g["group"]: g for g in groups}
    qa = []
    if dataset == "locomo":
        for qc in load_locomo(locomo_path or LOCOMO_PATH):
            g = str(qc.conv_id)
            if g in gmap:
                qa.append((g, qc.question, qc.gold_answer,
                           {e for e in qc.evidence_dia_ids}, f"category_{qc.category}"))
    else:
        for it in longmemeval_qa_items(lme_path or LONGMEMEVAL_PATH, max_items=max_items):
            if it.qid in gmap:
                qa.append((it.qid, it.question, it.answer, set(it.gold_ids),
                           it.question_type or "unknown"))
    return rows_gold, groups, gmap, qa


def _ctx(gd, keyset, max_chars):
    text = "\n\n".join(t for k, t in zip(gd["keys"], gd["texts"]) if k in keyset)
    return text[:max_chars]


def run(dataset="locomo", n=30, budget=0.20, qa_model="openai/gpt-4o-mini",
        judge_model="openai/gpt-4o", metric="auto", max_items=None, max_ctx_chars=200000,
        seed=0, cv_splits=None, conditions=None, workers=12, lme_path=None, locomo_path=None):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    metric = metric if metric != "auto" else ("token_f1" if dataset == "locomo" else "llm_judge")
    conditions = conditions or DEFAULT_CONDITIONS
    policy = [c for c in conditions if c in POLICY_CONDS]
    dedup = True
    if cv_splits is None and dataset != "locomo":
        cv_splits = 5
    rows_gold, groups, gmap, qa = _load(dataset, max_items, locomo_path, lme_path)
    gq = {g["group"]: g["questions"] for g in groups}
    rows_self = (rows_with(groups, lambda txt, ans: answer_overlap_labels(
        txt, ans, SELFSUP_THRESHOLD, SELFSUP_METRIC)) if "lre_self_sup" in policy else None)

    def _scores(name):
        if name == "recency":          return B.baseline_scores(rows_gold, "recency")
        if name == "content_salience": return B.baseline_scores(rows_gold, "content_salience", gq)
        if name == "lre_supervised":   return lre_qa.lre_scores(rows_gold, fuse=True, dedup=dedup, cv_splits=cv_splits)[0]
        if name == "lre_self_sup":     return lre_qa.lre_scores(rows_self, fuse=True, dedup=dedup, cv_splits=cv_splits)[0]
    score_sets = {c: _scores(c) for c in policy}

    def topk(group, scores):
        idx = [i for i, r in enumerate(rows_gold) if r.group == group]
        k = max(1, math.ceil(budget * len(idx)))
        return {rows_gold[i].key for i in sorted(idx, key=lambda i: -scores[i])[:k]}
    keepsets = {m: {g: topk(g, s) for g in gmap} for m, s in score_sets.items()}

    qa_client = OpenRouterClient(qa_model)
    judge = OpenRouterClient(judge_model) if metric == "llm_judge" else None
    rng = random.Random(seed)
    sample = rng.sample(qa, min(n, len(qa)))
    print(f"{dataset} downstream @ {int(budget*100)}% budget · metric={metric} · {len(sample)} "
          f"questions · conds={conditions} · qa={qa_model} · "
          f"judge={judge_model if metric=='llm_judge' else '-'} · {workers} workers\n")

    def _one(item):
        g, question, gold, gold_keys, qtype = item
        gd = gmap[g]
        ctx = {}
        for c in conditions:
            keyset = set(gd["keys"]) if c == "full" else (gold_keys if c == "oracle"
                                                          else keepsets[c][g])
            ctx[c] = _ctx(gd, keyset, max_ctx_chars)
        res = {}
        for c in conditions:
            if not ctx[c].strip():
                continue
            try:
                pred = qa_client.chat(build_qa_prompt(ctx[c], question))
            except Exception:
                continue
            s = llm_judge(judge, question, gold, pred) if metric == "llm_judge" else token_f1(pred, gold)
            res[c] = (s, _approx_tokens(ctx[c]))
        return qtype, res

    acc = {c: [] for c in conditions}
    toks = {c: [] for c in conditions}
    by_type = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, it) for it in sample]
        for done, f in enumerate(as_completed(futs), 1):
            qtype, res = f.result()
            for c, (s, tk) in res.items():
                acc[c].append(s); toks[c].append(tk)
                by_type.setdefault(qtype, {}).setdefault(c, []).append(s)
            if done % 25 == 0:
                print(f"  {done}/{len(sample)}")

    label = "accuracy" if metric == "llm_judge" else "token-F1"
    print(f"\n{'condition':>18} | {('mean ' + label):>14} | ~ctx tokens | n")
    print("-" * 56)
    cond_results = {}
    for c in conditions:
        v = float(np.mean(acc[c])) if acc[c] else float("nan")
        tk = int(np.mean(toks[c])) if toks[c] else 0
        cond_results[c] = {metric: v, "ctx_tokens": tk, "n": len(acc[c])}
        print(f"{c:>18} | {v:>14.3f} | {tk:>11,} | {len(acc[c])}")

    type_table = {qt: {c: float(np.mean(s)) for c, s in d.items()} for qt, d in by_type.items()}
    print(f"\nper-{'question-type' if dataset!='locomo' else 'category'} {label} "
          f"(rows=type, cols=condition): {len(type_table)} types")

    return {"dataset": dataset, "metric": metric, "budget": budget, "qa_model": qa_model,
            "judge_model": judge_model if metric == "llm_judge" else None,
            "n_sampled": len(sample), "conditions": cond_results, "by_type": type_table}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["locomo", "longmemeval"], default="locomo")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--budget", type=float, default=0.20)
    ap.add_argument("--max_items", type=int, default=None)
    ap.add_argument("--qa_model", default="openai/gpt-4o-mini")
    ap.add_argument("--judge_model", default="openai/gpt-4o")
    ap.add_argument("--metric", choices=["auto", "token_f1", "llm_judge"], default="auto")
    ap.add_argument("--max_ctx_chars", type=int, default=200000)
    ap.add_argument("--conditions", default=",".join(DEFAULT_CONDITIONS),
                    help="comma-separated; default = minimal strong set (add 'oracle' for the skyline)")
    ap.add_argument("--workers", type=int, default=12, help="parallel API calls")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    load_env()
    summary = run(args.dataset, args.n, args.budget, args.qa_model, args.judge_model,
                  args.metric, args.max_items, args.max_ctx_chars, args.seed,
                  conditions=[c.strip() for c in args.conditions.split(",") if c.strip()],
                  workers=args.workers)
    out = args.out or f"results/summaries/conv_qa_downstream_{args.dataset}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(summary, open(out, "w"), indent=2)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
