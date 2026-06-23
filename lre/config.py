from __future__ import annotations
from dataclasses import dataclass


@dataclass
class LREConfig:
    budget: int = 2048
    preserve_last_k: int = 5
    min_breadth: int = 3
    value_density: bool = True
