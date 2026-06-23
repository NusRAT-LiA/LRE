from __future__ import annotations
import argparse
import glob
import json
import os
import re
import sys

_FENCE_A = re.compile(r"^```python\s*", re.MULTILINE)
_FENCE_B = re.compile(r"^```\s*$", re.MULTILINE)


def clean_code(code: str) -> str:
    code = _FENCE_A.sub("", code)
    code = _FENCE_B.sub("", code)
    return code.strip()


def find_appworld_root(outputs_dir: str) -> str:
    d = os.path.abspath(outputs_dir)
    while d != os.path.dirname(d):
        if os.path.basename(d) == "appworld" and os.path.isdir(os.path.join(d, "data")):
            return d
        d = os.path.dirname(d)
    raise SystemExit(f"could not locate the AppWorld root (an 'appworld' dir with ./data) "
                     f"above {outputs_dir}")


def replay_one(AppWorld, task_id: str, exp_name: str, steps: list) -> dict:
    aw = AppWorld(task_id=task_id, experiment_name=exp_name)
    for s in steps:
        a = s.get("action", "")
        if a and a.strip():
            try:
                aw.execute(clean_code(a))
            except Exception:
                pass
    ev = aw.evaluate().to_dict()
    return {
        "task_id": task_id,
        "tgc_success": bool(ev.get("success")),
        "num_tests": ev.get("num_tests"),
        "num_passes": len(ev.get("passes", []) or []),
        "num_failures": len(ev.get("failures", []) or []),
        "self_reported": None,
        "source": "replay_eval",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs_dir", required=True, help=".../outputs/<...>/<model>_<tag>/<split>")
    ap.add_argument("--tag", default=None, help="rescore experiment namespace (default: derived)")
    ap.add_argument("--force", action="store_true", help="re-score even if tgc.json exists")
    a = ap.parse_args()

    outputs_dir = os.path.abspath(a.outputs_dir)
    os.chdir(find_appworld_root(outputs_dir))
    from appworld import AppWorld

    tag = a.tag or ("rescore_" + os.path.basename(os.path.dirname(outputs_dir)))
    dirs = sorted(glob.glob(os.path.join(outputs_dir, "task_*")))
    n = tgc = self_s = skipped = failed = 0
    for d in dirs:
        eh = os.path.join(d, "env_history.json")
        rp = os.path.join(d, "results.json")
        tj = os.path.join(d, "tgc.json")
        if not os.path.exists(eh):
            continue
        tid = os.path.basename(d).replace("task_", "")
        if os.path.exists(tj) and not a.force:
            rec = json.load(open(tj)); skipped += 1
        else:
            try:
                steps = json.load(open(eh))
                rec = replay_one(AppWorld, tid, tag, steps)
            except Exception as e:
                print(f"  REPLAY FAIL {tid}: {e!r}", flush=True); failed += 1; continue
            if os.path.exists(rp):
                rec["self_reported"] = bool(json.load(open(rp)).get("success"))
            json.dump(rec, open(tj, "w"), indent=2)
        n += 1
        tgc += int(rec["tgc_success"]); self_s += int(bool(rec.get("self_reported")))
        flip = " <== FLIP (self-report wrong)" if rec.get("self_reported") and not rec["tgc_success"] else ""
        print(f"  {tid:>12}  TGC={str(rec['tgc_success']):>5}  "
              f"({rec['num_passes']}/{rec['num_tests']})  self={rec.get('self_reported')}{flip}", flush=True)

    if n:
        print(f"\n=== replay-rescored n={n} (skipped {skipped} cached, {failed} failed) ===")
        print(f"  self-report: {self_s}/{n} = {100 * self_s / n:.1f}%   (agent self-report, not trusted)")
        print(f"  TRUE TGC:    {tgc}/{n} = {100 * tgc / n:.1f}%   <- use this; report.py reads tgc.json")
    else:
        print("no tasks with env_history.json found", file=sys.stderr); sys.exit(1)


if __name__ == "__main__":
    main()
