from __future__ import annotations
import argparse
import json
import os
import sys
import urllib.request

RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw")

LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
HF_REPO = "xiaowu0162/longmemeval"

def _verify_locomo(path):
    with open(path) as f:
        obj = json.load(f)
    assert isinstance(obj, list) and len(obj) == 10, f"expected 10 conversations, got {len(obj)}"
    n_qa = sum(len(c.get("qa", [])) for c in obj)
    assert n_qa > 0, "no QA pairs found"
    return f"10 conversations, {n_qa} QA pairs"


def _verify_lme(expected_q):
    def check(path):
        import ijson
        n_q = n_sess = 0
        with open(path, "rb") as f:
            for q in ijson.items(f, "item"):
                if "haystack_sessions" not in q or "answer" not in q:
                    raise AssertionError("an item is missing haystack_sessions/answer")
                n_sess += len(q["haystack_sessions"])
                n_q += 1
        assert n_q == expected_q, f"expected {expected_q} questions, got {n_q}"
        return f"{n_q} questions, {n_sess} haystack sessions total"
    return check


DATASETS = {
    "locomo10.json": ("locomo", _verify_locomo),
    "longmemeval_s.json": ("hf", _verify_lme(500)),
}


def _http_download(url, tmp_path):
    req = urllib.request.Request(url, headers={"User-Agent": "lre-eviction/0.1"})
    with urllib.request.urlopen(req) as r, open(tmp_path, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        got = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            got += len(chunk)
            if total:
                print(f"\r    {got/1e6:8.1f} / {total/1e6:.1f} MB", end="", flush=True)
        print()
    if total and got != total:
        raise IOError(f"truncated download: got {got} of {total} bytes")


def _fetch(filename, source, tmp_path):
    if source == "locomo":
        print(f"    GET {LOCOMO_URL}")
        _http_download(LOCOMO_URL, tmp_path)
        return
    remote = filename.removesuffix(".json")
    try:
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(repo_id=HF_REPO, filename=remote, repo_type="dataset")
        _copy(p, tmp_path)
    except ImportError:
        url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/{remote}"
        print(f"    (huggingface_hub not installed) GET {url}")
        _http_download(url, tmp_path)


def _copy(src, dst):
    with open(src, "rb") as a, open(dst, "wb") as b:
        while chunk := a.read(1 << 22):
            b.write(chunk)


def _verified(path, verify) -> str | None:
    if not os.path.exists(path):
        return None
    try:
        return verify(path)
    except Exception as e:
        print(f"    existing file FAILS verification ({e}) — re-downloading")
        return None


def main():
    argparse.ArgumentParser().parse_args()

    os.makedirs(RAW, exist_ok=True)
    failures = []
    for filename, (source, verify) in DATASETS.items():
        dest = os.path.join(RAW, filename)
        print(f"[{filename}]")
        desc = _verified(dest, verify)
        if desc:
            print(f"    already complete: {desc}")
            continue
        tmp = dest + ".part"
        try:
            _fetch(filename, source, tmp)
            desc = verify(tmp)
            os.replace(tmp, dest)
            print(f"    OK: {desc}  ({os.path.getsize(dest)/1e6:.1f} MB) -> {dest}")
        except Exception as e:
            failures.append((filename, e))
            print(f"    FAILED: {e}")
            if os.path.exists(tmp):
                os.remove(tmp)

    print("\nAppWorld (agents) is installed separately:")
    print("  pip install appworld && appworld install && appworld download data")
    if failures:
        sys.exit(f"\n{len(failures)} download(s) failed: {[f for f, _ in failures]}")
    print("\nall datasets present and complete.")


if __name__ == "__main__":
    main()
