# ACON integration patch

A single, additive edit to `microsoft/acon@d63f9ae18959dc7215ff62899c94c5e8c56847ae`. No existing
ACON line is modified — the diff contains only `+` lines.

## Apply

```bash
git submodule update --init experiments/agents/acon
git -C experiments/agents/acon checkout d63f9ae18959dc7215ff62899c94c5e8c56847ae
git -C experiments/agents/acon apply ../patch/01_memory_lre.diff
pip install -e experiments/agents/acon
```

## `01_memory_lre.diff` — modifies only `src/productive_agents/agents/memory.py`

Three additive insertions:

1. `MemoryManager.__init__`: `self.lre_selector = None`.
2. `co_type == "history"` block: when `baseline_strategy == "lre"`, instantiate
   `LRESelector(lre_model_path, tokenizer=…, value_density=…)` (imports `from lre import LRESelector`).
3. `optimize_history(...)`: new `elif self.baseline_strategy == "lre"` branch — takes the older
   turns (everything but the system prompt, first-user prompt, and preserved last-k) and calls
   `select_turns(older, task, token_budget=history_summarization_threshold)`. Extractive, no LLM call.

## Config keys consumed by the patched branch

Set in `experiments/agents/configs/*.yaml`:

- `baseline_strategy: "lre"` — selects the patched branch.
- `lre_model_path: <abs path | "">` — trained scorer; empty string falls back to recency.
- `lre_value_density: true|false` — rank by score/token vs raw score.
- `history_summarization_threshold: <int>` — hard token cap on the kept older turns.
- `preserve_last_k_turns: <int>` — most-recent turns always retained.
