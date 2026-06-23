def neural_calls_per_unit(name: str) -> int:
    return 1 if (name.startswith("dense_") or name == "llmlingua") else 0


def method_cost(name: str, avg_tokens: float) -> dict:
    return {"neural_calls_per_unit": neural_calls_per_unit(name)}
