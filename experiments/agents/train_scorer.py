from __future__ import annotations
import argparse
import json
import os

import numpy as np

from lre import build_rows, loto_auc, Scorer, FEATURE_ORDER


def rank_metrics(y, oof, groups, ks=(1, 3, 5)):
    y, oof, groups = np.asarray(y), np.asarray(oof), np.asarray(groups)
    rec = {k: [] for k in ks}
    mrr = []
    for g in np.unique(groups):
        gy, gs = y[groups == g], oof[groups == g]
        if gy.sum() == 0:
            continue
        ranked = gy[np.argsort(-gs)]
        for k in ks:
            rec[k].append(ranked[:k].sum() / gy.sum())
        hit = np.where(ranked == 1)[0]
        mrr.append(1.0 / (hit[0] + 1) if len(hit) else 0.0)
    return {k: float(np.mean(v)) for k, v in rec.items() if v}, (float(np.mean(mrr)) if mrr else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", required=True,
                    help="ACON outputs train-split dir containing task_*/appworld_trajectory.json")
    ap.add_argument("--backend", default="lr", choices=["lr", "gbt"],
                    help="lr = paper learner; gbt = robustness arm")
    ap.add_argument("--out", default=None, help="output joblib path (default: results/lre_model_<backend>.joblib)")
    ap.add_argument("--min_breadth", type=int, default=3,
                    help="quotation-label sharpness: id reused by >= k later steps (paper default 3)")
    args = ap.parse_args()

    out = args.out or f"results/lre_model_{args.backend}.joblib"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    X, y, groups = build_rows(args.outputs, min_breadth=args.min_breadth)
    X, y, groups = np.asarray(X, float), np.asarray(y, int), np.asarray(groups)
    n_tasks = len(set(groups.tolist()))
    print(f"rows={len(y)}  positives={y.mean():.3f}  tasks={n_tasks}  feats={len(FEATURE_ORDER)}  "
          f"backend={args.backend}  min_breadth={args.min_breadth}")
    if n_tasks < 2 or y.sum() < 5:
        raise SystemExit("not enough labeled data — generate more train trajectories first.")

    auc, oof = loto_auc(X, y, groups, backend=args.backend)
    rec, mrr = rank_metrics(y, oof, groups)
    print(f"LOTO AUC={auc:.3f}  |  R@1={rec.get(1, float('nan')):.2f} "
          f"R@3={rec.get(3, float('nan')):.2f} R@5={rec.get(5, float('nan')):.2f}  MRR={mrr:.2f}")

    scorer = Scorer(backend=args.backend).fit(X, y)
    scorer.save(out)
    meta = {
        "backend": args.backend, "loto_auc": auc, "r_at_k": rec, "mrr": mrr,
        "n_rows": int(len(y)), "n_tasks": n_tasks, "pos_rate": float(y.mean()),
        "min_breadth": args.min_breadth, "features": FEATURE_ORDER, "train_outputs": args.outputs,
    }
    meta_path = out.replace(".joblib", "_meta.json")
    json.dump(meta, open(meta_path, "w"), indent=2)
    summ_dir = os.path.join(os.path.dirname(out) or ".", "summaries")
    os.makedirs(summ_dir, exist_ok=True)
    summ_path = os.path.join(summ_dir, os.path.basename(meta_path))
    json.dump(meta, open(summ_path, "w"), indent=2)
    print(f"saved -> {out}")
    print(f"meta  -> {meta_path}")
    print(f"committed copy -> {summ_path}")


if __name__ == "__main__":
    main()
