# Datasets

`python data/download.py` fetches the two conversational-QA datasets the experiments use into
`data/raw/` (gitignored). Each file is stream-verified (count + required fields) before being moved
into place, so a file that exists here is guaranteed complete.

| file | source | size | contents |
|---|---|---|---|
| `locomo10.json` | [snap-research/locomo](https://github.com/snap-research/locomo) (GitHub raw) | ~2.9 MB | 10 long conversations with per-QA gold `evidence` turn ids |
| `longmemeval_s.json` | HF [`xiaowu0162/longmemeval`](https://huggingface.co/datasets/xiaowu0162/longmemeval) | ~278 MB | 500 questions, each with its own ~50-session haystack; labels at SESSION granularity (`answer_session_ids`) |

The `longmemeval_m` (~2.7 GB, ~500-session haystacks) and `longmemeval_oracle` variants are
**intentionally excluded** for memory reasons — `_m` OOMs an 8 GB box. `longmemeval_s.json` is itself
read with a streaming loader (`dataset.iter_longmemeval`, ijson) so the 278 MB file isn't held in
memory whole.

**AppWorld** (the agent experiments) is not downloaded here. It installs via its own CLI into the
cloned ACON experiment directory (see the repo README for the full pinned flow):

```bash
# clone + editable install at the pinned commit (0.2.0.dev0; there is no 0.2.0 on PyPI)
git lfs install
git clone https://github.com/StonyBrookNLP/appworld
git -C appworld checkout a072b7a86e7c1d5b1d7175659d750ebb9b79f10a
pip install -e appworld
appworld install          # unpacks apps + tests; finds bundles via the installed package (run from anywhere)
appworld download data    # if the S3 download stalls, copy a data/ dir from another 0.2.0 checkout instead
```
