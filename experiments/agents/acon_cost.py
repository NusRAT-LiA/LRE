from __future__ import annotations
import argparse
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SUMM = os.path.join(HERE, "..", "..", "results", "summaries")


def encoder():
    try:
        import tiktoken
        enc = tiktoken.get_encoding("o200k_base")
        return lambda s: len(enc.encode(s)), "tiktoken:o200k_base"
    except Exception:
        return (lambda s: max(1, len(s) // 4)), "chars/4 (tiktoken unavailable)"


def compressor_usage(task_dir, ntok=None):
    ntok = ntok or encoder()[0]
    p = os.path.join(task_dir, "history_optimizer_history.json")
    out = {"calls": 0, "in_tok": 0, "out_tok": 0}
    if not os.path.exists(p):
        return out
    try:
        events = json.load(open(p))
    except Exception:
        return out
    for e in events:
        strs = [x for x in e if isinstance(x, str)]
        if len(strs) < 3:
            continue
        out["calls"] += 1
        out["in_tok"] += ntok(strs[0]) + ntok(strs[1])
        out["out_tok"] += ntok(strs[2])
    return out


def task_true_tokens(task_dir, ntok=None):
    c = json.load(open(os.path.join(task_dir, "token_usage_and_cost.json")))
    comp = compressor_usage(task_dir, ntok)
    ai, ao = c.get("total_input_tokens", 0), c.get("total_output_tokens", 0)
    return {
        "agent_in": ai, "agent_out": ao,
        "comp_calls": comp["calls"], "comp_in": comp["in_tok"], "comp_out": comp["out_tok"],
        "true_in": ai + comp["in_tok"], "true_out": ao + comp["out_tok"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help=".../experiments/appworld/outputs")
    ap.add_argument("--model", default="openai/gpt-4.1-mini")
    ap.add_argument("--arms", default="acon_history")
    ap.add_argument("--buckets", default="easy,med,hard")
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--split", default="test_normal")
    ap.add_argument("--save", action="store_true", help="write results/summaries/acon_cost.json")
    a = ap.parse_args()

    ntok, enc_name = encoder()
    dm = a.model.replace("/", "_")
    out = {}
    for arm in a.arms.split(","):
        rows = []
        for s in a.seeds.split(","):
            for b in a.buckets.split(","):
                d = os.path.join(a.base, f"{dm}_{arm}_{b}_s{s}", a.split)
                for td in sorted(glob.glob(os.path.join(d, "task_*"))):
                    if os.path.exists(os.path.join(td, "token_usage_and_cost.json")):
                        rows.append(task_true_tokens(td, ntok))
        if rows:
            n = len(rows)
            out[arm] = {"n": n, **{k: sum(r[k] for r in rows) / n for k in rows[0]}}

    print(f"\n== ACON TRUE token usage (agent + recovered compressor; {enc_name}) ==  [per task, mean]")
    print(f"  {'arm':>14} | {'agent_in':>9} {'comp_in':>8} {'true_in':>9} {'true_TOT':>9} | "
          f"{'comp_calls':>10}")
    for arm, v in out.items():
        true_tot = v['true_in'] + v['true_out']
        v['true_tot'] = true_tot
        print(f"  {arm:>14} | {v['agent_in']:9.0f} {v['comp_in']:8.0f} {v['true_in']:9.0f} {true_tot:9.0f} | "
              f"{v['comp_calls']:10.2f}   (n={v['n']})")

    if a.save:
        os.makedirs(SUMM, exist_ok=True)
        path = os.path.join(SUMM, "acon_cost.json")
        json.dump({"encoder": enc_name, "model": a.model, "by_arm": out}, open(path, "w"), indent=2)
        print(f"\n  saved -> {path}")


if __name__ == "__main__":
    main()
