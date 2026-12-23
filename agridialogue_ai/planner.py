"""Learn from expert interviews which missing details to ask about first."""
from __future__ import annotations

from collections import Counter, defaultdict

from .slots import PATTERNS, find_slots


class QuestionPlanner:
    """P(detail is in the expert's opening questions | decision type), shrunk toward the overall rate."""

    def __init__(self, strength: float = 10.0) -> None:
        self.strength = strength
        self.examples = 0
        self.rate: dict[str, float] = {s: 0.0 for s in PATTERNS}
        self.by_type: dict[str, dict[str, float]] = {}

    def fit(self, examples: list[tuple[str, str]]) -> "QuestionPlanner":
        """Each example is (decision type, text of the expert's opening questions)."""
        overall, counts, sizes = Counter(), defaultdict(Counter), Counter()
        for kind, text in examples:
            asked = find_slots(text)
            sizes[kind] += 1
            overall.update(asked)
            counts[kind].update(asked)
        self.examples = len(examples)
        self.rate = {s: overall[s] / max(len(examples), 1) for s in PATTERNS}
        self.by_type = {
            k: {s: (counts[k][s] + self.strength * self.rate[s]) / (n + self.strength) for s in PATTERNS}
            for k, n in sizes.items()
        }
        return self

    def rank(self, decision_type: str | None, known: set[str]) -> list[str]:
        rates = self.by_type.get(decision_type or "", self.rate)
        return sorted((s for s in PATTERNS if s not in known), key=lambda s: -rates[s])
