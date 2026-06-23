from __future__ import annotations
import argparse
import os

from appworld import load_task_ids

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "task_ids")
DIFF = {1: "easy", 2: "med", 3: "hard"}
EXPECTED = {"easy": 57, "med": 48, "hard": 63}


def _write(name, ids):
    path = os.path.join(OUT, name)
    with open(path, "w") as f:
        f.write("\n".join(ids) + "\n")
    return path


def scenario_spread(ids, k):
    seen, out = set(), []
    for tid in ids:
        scn = tid.split("_")[0]
        if scn not in seen:
            seen.add(scn)
            out.append(tid)
            if len(out) == k:
                break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_n", type=int, default=90,
                    help="train-rollout subset size; AppWorld train is 90 (an earlier '105' was wrong). Clamps to the split size.")
    ap.add_argument("--robustness_k", type=int, default=12, help="scenario-spread subset size")
    ap.add_argument("--allow_count_mismatch", action="store_true", help="don't fail on 57/48/63 drift")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    buckets = {}
    for d, name in DIFF.items():
        ids = list(load_task_ids("test_normal", difficulty=d))
        buckets[name] = ids
        _write(f"{name}_ids.txt", ids)
        exp = EXPECTED[name]
        flag = "OK" if len(ids) == exp else f"!! expected {exp}"
        print(f"  test_normal {name:>4} (difficulty {d}): {len(ids):>3} tasks  {flag}")
    bad = [n for n in EXPECTED if len(buckets[n]) != EXPECTED[n]]
    if bad and not a.allow_count_mismatch:
        raise SystemExit(f"GUARD #8 FAILED: bucket count drift in {bad} (expected 57/48/63). "
                         f"Re-check the AppWorld data version, or pass --allow_count_mismatch.")

    train = list(load_task_ids("train"))
    n = min(a.train_n, len(train))
    if a.train_n > len(train):
        print(f"  !! train split has only {len(train)} tasks (< requested {a.train_n}); using all "
              f"{len(train)}. The scorer is s{len(train)}, NOT s{a.train_n} — name/report it honestly.")
    _write("train_all_ids.txt", train)
    _write(f"train_{n}_ids.txt", train[:n])
    print(f"  train: {len(train)} total -> froze full + first {n} (deterministic subset)")

    dev = list(load_task_ids("dev"))
    _write("dev_ids.txt", dev)
    print(f"  dev: {len(dev)} tasks (frozen; optional expansion pool, not used by default)")

    half = a.robustness_k // 2
    rob = (scenario_spread(buckets["med"], half)
           + scenario_spread(buckets["hard"], a.robustness_k - half))
    _write("robustness12.txt", rob)
    print(f"  robustness: {len(rob)} scenario-spread tasks "
          f"({half} med + {a.robustness_k - half} hard) -> robustness12.txt")

    print(f"\nwrote -> {OUT}")


if __name__ == "__main__":
    main()
