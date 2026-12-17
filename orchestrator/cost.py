"""
Token cost tracking, per agent. This is what "the meeting cost" is built from.
"""
import threading
from collections import defaultdict

# USD per 1M tokens (input, output). Check the provider's pricing page and edit if needed.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (3.00, 15.00),
    "claude-haiku-5-5": (1.00, 5.00),
}


def price_for(model_name: str):
    for key, price in PRICES.items():
        if key in model_name:
            return price
    return None


class CostTracker:
    def __init__(self, model_name: str):
        self.price = price_for(model_name)
        self.tokens = defaultdict(lambda: [0, 0])  # agent -> [input, output]
        self._lock = threading.Lock()              # agents can run in parallel

    def add(self, agent: str, message) -> None:
        usage = getattr(message, "usage_metadata", None) or {}
        with self._lock:
            self.tokens[agent][0] += usage.get("input_tokens", 0)
            self.tokens[agent][1] += usage.get("output_tokens", 0)

    def add_messages(self, agent: str, messages) -> None:
        for m in messages:
            if m.type == "ai":
                self.add(agent, m)

    def merge(self, other: "CostTracker") -> None:
        """Add another tracker's tokens to this one (e.g. the front desk's into the meeting)."""
        for agent, (tin, tout) in other.tokens.items():
            with self._lock:
                self.tokens[agent][0] += tin
                self.tokens[agent][1] += tout

    def usd(self, tokens_in: int, tokens_out: int):
        if not self.price:
            return None
        return (tokens_in * self.price[0] + tokens_out * self.price[1]) / 1e6

    def rows(self):
        """[(agent, tokens_in, tokens_out, usd)] plus a total row."""
        with self._lock:
            out = [(a, t[0], t[1], self.usd(t[0], t[1])) for a, t in self.tokens.items()]
        tin = sum(r[1] for r in out)
        tout = sum(r[2] for r in out)
        out.append(("TOTAL", tin, tout, self.usd(tin, tout)))
        return out