from __future__ import annotations
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NO_COMPRESSOR = {"nocomp", "fifo", "lre", "recency"}


def _load(path):
    try:
        return json.load(open(path))
    except Exception:
        return None


def bucket_ids(task_ids_dir, bucket):
    p = os.path.join(task_ids_dir, f"{bucket}_ids.txt")
    if not os.path.exists(p):
        raise SystemExit(f"missing {p} — run make_task_ids.py first")
    return [x.strip() for x in open(p) if x.strip()]


def unit_dir(base, model, arm, bucket, seed, split):
    return os.path.join(base, f"{model.replace('/', '_')}_{arm}_{bucket}_s{seed}", split)


def task_tgc(tdir):
    tj = _load(os.path.join(tdir, "tgc.json"))
    if tj is not None and "tgc_success" in tj:
        return bool(tj["tgc_success"])
    return None


def task_cost(tdir):
    c = _load(os.path.join(tdir, "token_usage_and_cost.json")) or {}
    r = _load(os.path.join(tdir, "results.json")) or {}
    if not c:
        return None
    req = c.get("total_requests", 0) or 0
    hoh = _load(os.path.join(tdir, "history_optimizer_history.json"))
    comp_calls = len(hoh) if isinstance(hoh, list) else 0
    return {
        "in_tok": c.get("total_input_tokens", 0),
        "tot_tok": c.get("total_tokens", 0),
        "req": req,
        "steps": r.get("iterations", 0) or 0,
        "in_per_req": (c.get("total_input_tokens", 0) / req) if req else 0.0,
        "comp_calls": comp_calls,
    }


def collect(base, model, arm, seeds, split, buckets, task_ids_dir):
    out = {b: {"seed_tgc": [], "n_done": [], "n_total": len(bucket_ids(task_ids_dir, b))} for b in buckets}
    costs, pertask, missing, ran = [], {}, 0, 0
    for s in seeds:
        for b in buckets:
            ids = bucket_ids(task_ids_dir, b)
            got = []
            for tid in ids:
                tdir = os.path.join(unit_dir(base, model, arm, b, s, split), f"task_{tid}")
                if os.path.exists(os.path.join(tdir, "results.json")):
                    ran += 1
                tg = task_tgc(tdir)
                if tg is None:
                    if os.path.exists(os.path.join(tdir, "results.json")):
                        missing += 1
                    continue
                got.append(tg); pertask[(b, tid, s)] = tg
                c = task_cost(tdir)
                if c:
                    costs.append(c)
            if ids:
                out[b]["seed_tgc"].append(100.0 * sum(got) / len(got) if got else float("nan"))
                out[b]["n_done"].append(len(got))
    return out, costs, pertask, missing, ran


def msd(xs):
    xs = [x for x in xs if not np.isnan(x)]
    if not xs:
        return float("nan"), float("nan")
    m = float(np.mean(xs))
    se = float(np.std(xs, ddof=1) / np.sqrt(len(xs))) if len(xs) > 1 else 0.0
    return m, se


def sign_test(pertask_a, pertask_b):
    keys = set(pertask_a) & set(pertask_b)
    win = sum(1 for k in keys if pertask_a[k] and not pertask_b[k])
    loss = sum(1 for k in keys if pertask_b[k] and not pertask_a[k])
    tie = len(keys) - win - loss
    p = float("nan")
    if win + loss > 0:
        try:
            from scipy.stats import binomtest
            p = binomtest(win, win + loss, 0.5).pvalue
        except Exception:
            pass
    return win, loss, tie, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="ACON outputs dir (…/experiments/appworld/outputs)")
    ap.add_argument("--model", default="openai/gpt-4.1-mini")
    ap.add_argument("--split", default="test_normal")
    ap.add_argument("--arms", default="nocomp,fifo,acon_history,lre")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--buckets", default="med,hard")
    ap.add_argument("--compare", default="lre,acon_history", help="two arms for the paired sign test")
    ap.add_argument("--task_ids_dir", default=os.path.join(HERE, "task_ids"))
    ap.add_argument("--save", nargs="?", const=os.path.join(HERE, "..", "..", "results", "summaries",
                    "agent_report.json"), default=None,
                    help="write the per-baseline results to JSON (default: results/summaries/agent_report.json)")
    a = ap.parse_args()

    arms = a.arms.split(",")
    seeds = [int(s) for s in a.seeds.split(",")]
    buckets = a.buckets.split(",")

    data = {}
    for arm in arms:
        data[arm] = collect(a.base, a.model, arm, seeds, a.split, buckets, a.task_ids_dir)

    print("\n## METRIC INTEGRITY (true-TGC coverage)")
    any_missing = False
    for arm in arms:
        _, _, _, missing, ran = data[arm]
        flag = "" if missing == 0 else f"  !! {missing} ran-but-unscored -> run replay_eval.py"
        any_missing = any_missing or missing > 0
        print(f"  {arm:>14}: {ran - missing}/{ran} run tasks have true TGC{flag}")
    if any_missing:
        print("  WARNING: tasks without tgc.json are EXCLUDED from TGC (never counted via self-report).")

    print(f"\n## ACCURACY — TGC% mean±SE over seeds {seeds}  (n=done/total per seed)")
    print(f"  {'arm':>14} | " + " | ".join(f"{b:>16}" for b in buckets))
    for arm in arms:
        cells = []
        for b in buckets:
            m, se = msd(data[arm][0][b]["seed_tgc"])
            nd = data[arm][0][b]["n_done"]
            nt = data[arm][0][b]["n_total"]
            done = f"{min(nd)}-{max(nd)}" if nd else "0"
            cells.append(f"{m:5.1f}±{se:4.1f} ({done}/{nt})" if not np.isnan(m) else f"{'--':>16}")
        print(f"  {arm:>14} | " + " | ".join(f"{c:>16}" for c in cells))

    print("\n## COST per task (measured)   [peak proxy = input tokens / request]")
    print(f"  {'arm':>14} | {'in_tok':>8} {'tot_tok':>8} {'in/req':>7} {'req':>5} "
          f"{'steps':>5} {'cLLM':>5}")
    for arm in arms:
        costs = data[arm][1]
        if not costs:
            print(f"  {arm:>14} |   (no runs)")
            continue
        def mc(k): return np.mean([c[k] for c in costs])
        tag = "0 (no compressor)" if arm in NO_COMPRESSOR else "compressor"
        print(f"  {arm:>14} | {mc('in_tok'):8.0f} {mc('tot_tok'):8.0f} {mc('in_per_req'):7.0f} "
              f"{mc('req'):5.1f} {mc('steps'):5.1f} {mc('comp_calls'):5.1f}   {tag}")
    print("  cLLM = compression LLM calls (from history_optimizer_history.json): 0 for FIFO/LRE/nocomp, >0 for ACON.")

    ca, cb = a.compare.split(",")
    sign = {}
    if ca in data and cb in data:
        for b in buckets:
            pa = {k: v for k, v in data[ca][2].items() if k[0] == b}
            pb = {k: v for k, v in data[cb][2].items() if k[0] == b}
            w, l, t, p = sign_test(pa, pb)
            sign[b] = {"wins_a": w, "wins_b": l, "ties": t, "p": None if np.isnan(p) else p}

    if a.save:
        out = {"model": a.model, "split": a.split, "seeds": seeds, "buckets": buckets, "arms": {}}
        for arm in arms:
            per_bucket, costs, _, missing, ran = data[arm]
            tgc = {}
            for b in buckets:
                m, se = msd(per_bucket[b]["seed_tgc"])
                tgc[b] = {"tgc_mean": None if np.isnan(m) else m,
                          "tgc_se": None if np.isnan(se) else se,
                          "n_done": per_bucket[b]["n_done"],
                          "n_total": per_bucket[b]["n_total"]}
            cost = ({k: float(np.mean([c[k] for c in costs]))
                     for k in ("in_tok", "tot_tok", "in_per_req", "req", "steps", "comp_calls")}
                    if costs else {})
            out["arms"][arm] = {
                "tgc": tgc,
                "cost_per_task": cost,
                "has_compressor": arm not in NO_COMPRESSOR,
                "metric_integrity": {"run_tasks": ran, "with_true_tgc": ran - missing},
            }
        out["sign_test"] = {"compare": a.compare, "by_bucket": sign}
        path = os.path.abspath(a.save)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        json.dump(out, open(path, "w"), indent=2)
        print(f"\n  saved per-baseline results -> {path}")


if __name__ == "__main__":
    main()
