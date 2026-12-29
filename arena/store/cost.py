"""Token and dollar accounting with a hard budget guard.

Prices are expressed as USD per 1,000 tokens, split into input and output.
``CostTracker`` accumulates cost and can enforce a hard budget: a call that
would push the total over budget raises ``BudgetExceeded`` and is NOT recorded
(check-before-commit), leaving the tracker's totals unchanged.
"""

from __future__ import annotations

import threading
import warnings
from typing import Any, Dict, Optional


class BudgetExceeded(Exception):
    """Raised when an ``add`` call would push total cost over the budget."""


# USD per 1,000 tokens (list prices, December 2026; check before a large run).
# "unknown" is the fallback used for unpriced models.
PRICES: Dict[str, Dict[str, float]] = {
    "claude-fable-5-2": {"input": 0.008, "output": 0.040},
    "claude-opus-5-6": {"input": 0.004, "output": 0.020},
    "claude-opus-5-5": {"input": 0.004, "output": 0.020},
    "claude-opus-4-8": {"input": 0.005, "output": 0.025},
    "claude-sonnet-5-6": {"input": 0.002, "output": 0.010},
    "claude-sonnet-5-5": {"input": 0.002, "output": 0.010},
    "claude-haiku-5-5": {"input": 0.0001, "output": 0.0005},
    "claude-haiku-4-5": {"input": 0.001, "output": 0.005},
    "cheap-model": {"input": 0.0005, "output": 0.0015},
    "expensive-model": {"input": 0.015, "output": 0.075},
    "unknown": {"input": 0.0, "output": 0.0},
}


class CostTracker:
    """Accumulate token and dollar cost, optionally enforcing a hard budget.

    ``prices`` maps model name -> {"input": usd_per_1k, "output": usd_per_1k}.
    If omitted, the module-level ``PRICES`` table is used. An unpriced model
    falls back to the "unknown" entry (0.0) and emits a warning.
    """

    def __init__(self, budget_usd: Optional[float] = None, prices=None):
        self.budget_usd = budget_usd
        self.prices: Dict[str, Dict[str, float]] = (
            dict(prices) if prices is not None else dict(PRICES)
        )
        self._lock = threading.Lock()
        self.total_usd: float = 0.0
        self.by_model: Dict[str, Dict[str, float]] = {}
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0

    def _price_for(self, model: str) -> Dict[str, float]:
        if model in self.prices:
            return self.prices[model]
        warnings.warn(
            f"No price for model {model!r}; falling back to zero-cost 'unknown'.",
            stacklevel=2,
        )
        return self.prices.get("unknown", {"input": 0.0, "output": 0.0})

    def cost_of(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """Compute the cost of a call without recording it."""
        price = self._price_for(model)
        return (
            input_tokens / 1000.0 * price.get("input", 0.0)
            + output_tokens / 1000.0 * price.get("output", 0.0)
        )

    def add(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """Record a call's tokens and cost; return the incremental cost.

        Check-before-commit: if a budget is set and recording this call would
        push ``total_usd`` past it, raise ``BudgetExceeded`` WITHOUT recording
        anything (totals stay unchanged).
        """
        cost = self.cost_of(model, input_tokens, output_tokens)
        with self._lock:
            if self.budget_usd is not None and self.total_usd + cost > self.budget_usd:
                raise BudgetExceeded(
                    f"Adding ${cost:.6f} for {model!r} would exceed budget "
                    f"${self.budget_usd:.6f} (current total ${self.total_usd:.6f})."
                )
            self.total_usd += cost
            self.total_input_tokens += input_tokens
            self.total_output_tokens += output_tokens
            entry = self.by_model.setdefault(
                model,
                {"input_tokens": 0, "output_tokens": 0, "usd": 0.0, "calls": 0},
            )
            entry["input_tokens"] += input_tokens
            entry["output_tokens"] += output_tokens
            entry["usd"] += cost
            entry["calls"] += 1
        return cost

    def remaining(self) -> Optional[float]:
        """Return budget minus total spent, or None if no budget is set."""
        if self.budget_usd is None:
            return None
        return self.budget_usd - self.total_usd

    def summary(self) -> Dict[str, Any]:
        return {
            "total_usd": self.total_usd,
            "budget_usd": self.budget_usd,
            "remaining": self.remaining(),
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "by_model": {m: dict(v) for m, v in self.by_model.items()},
        }
