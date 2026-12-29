"""Sequential Probability Ratio Test (SPRT) for pairwise agent comparison.

Wald's SPRT lets a tournament stop early once there is enough evidence that
agent A's win probability against agent B is at least ``p1`` (H1) versus a null
of ``p0`` (H0).

Draw handling
-------------
Each game supplies a ``score`` in {1, 0.5, 0} from A's perspective. We model the
game as a Bernoulli win for A with success probability ``p`` and treat a draw as
half a win plus half a loss. Concretely, for a game with score ``s`` the
contribution to the cumulative log-likelihood ratio is::

    s * log(p1/p0) + (1 - s) * log((1-p1)/(1-p0))

For s in {0, 1} this is exactly the standard Bernoulli LLR increment; for a draw
(s = 0.5) it is the average of a win and a loss increment, i.e. half a win and
half a loss, which is the documented choice here.
"""
from __future__ import annotations

import math


class SPRT:
    def __init__(self, p0: float = 0.5, p1: float = 0.55, alpha: float = 0.05, beta: float = 0.05):
        self.p0 = p0
        self.p1 = p1
        self.alpha = alpha
        self.beta = beta
        # Wald acceptance boundaries on the log scale.
        self.upper = math.log((1.0 - beta) / alpha)   # accept H1 at or above
        self.lower = math.log(beta / (1.0 - alpha))   # accept H0 at or below
        # Per-outcome LLR increments.
        self._win_inc = math.log(p1 / p0)
        self._loss_inc = math.log((1.0 - p1) / (1.0 - p0))
        self.reset()

    def reset(self) -> None:
        self.llr = 0.0
        self.n = 0
        self.wins = 0.0

    def _verdict(self) -> str:
        if self.llr >= self.upper:
            return "accept_h1"
        if self.llr <= self.lower:
            return "accept_h0"
        return "continue"

    def decision(self) -> str:
        """Current verdict without recording a new game."""
        return self._verdict()

    def update(self, score: float) -> str:
        """Record one game (score in {1, 0.5, 0}) and return the verdict."""
        self.n += 1
        self.wins += score
        self.llr += score * self._win_inc + (1.0 - score) * self._loss_inc
        return self._verdict()
