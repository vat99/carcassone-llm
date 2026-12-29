"""Glicko-2 rating system with an optional anchored reference agent.

Implements the canonical Glicko-2 update from Glickman's paper
("Example of the Glicko-2 system", glicko.net/glicko/glicko2.pdf).

Ratings are stored on the human-readable Glicko scale (rating ~1500, rd ~350);
the update converts to the internal ``mu``/``phi`` scale, performs the update,
and converts back.

``RatingSystem`` is a convenience wrapper that accumulates pairwise game
results and runs a rating period per ``update()`` call, optionally holding one
agent's rating fixed to keep the overall scale anchored across runs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# Glicko-2 conversion constant (173.7178).
_SCALE = 173.7178
_DEFAULT_RATING = 1500.0


@dataclass
class Glicko2Rating:
    rating: float = 1500.0
    rd: float = 350.0
    vol: float = 0.06


class Glicko2:
    """Core Glicko-2 rater implementing a single rating-period update."""

    def __init__(self, tau: float = 0.5, epsilon: float = 1e-6):
        self.tau = tau
        self.epsilon = epsilon

    # --- scale conversions -------------------------------------------------
    @staticmethod
    def _to_mu(rating: float) -> float:
        return (rating - _DEFAULT_RATING) / _SCALE

    @staticmethod
    def _to_phi(rd: float) -> float:
        return rd / _SCALE

    @staticmethod
    def _to_rating(mu: float) -> float:
        return mu * _SCALE + _DEFAULT_RATING

    @staticmethod
    def _to_rd(phi: float) -> float:
        return phi * _SCALE

    @staticmethod
    def _g(phi: float) -> float:
        return 1.0 / math.sqrt(1.0 + 3.0 * phi * phi / (math.pi * math.pi))

    @staticmethod
    def _E(mu: float, mu_j: float, phi_j: float) -> float:
        return 1.0 / (1.0 + math.exp(-Glicko2._g(phi_j) * (mu - mu_j)))

    def rate(
        self,
        player: Glicko2Rating,
        opponents: List[Tuple[Glicko2Rating, float]],
    ) -> Glicko2Rating:
        """Return the player's updated rating after a rating period.

        ``opponents`` is a list of ``(opponent_rating, score)`` where score is
        1 (win) / 0.5 (draw) / 0 (loss) from the *player's* perspective.
        """
        mu = self._to_mu(player.rating)
        phi = self._to_phi(player.rd)
        sigma = player.vol

        # Step 3: no games -> only RD increases (phi grows by volatility).
        if not opponents:
            phi_star = math.sqrt(phi * phi + sigma * sigma)
            return Glicko2Rating(
                rating=self._to_rating(mu),
                rd=self._to_rd(phi_star),
                vol=sigma,
            )

        # Step 3: estimated variance v of the player's rating from game outcomes.
        v_inv = 0.0
        delta_sum = 0.0
        for opp, score in opponents:
            mu_j = self._to_mu(opp.rating)
            phi_j = self._to_phi(opp.rd)
            g_j = self._g(phi_j)
            e_j = self._E(mu, mu_j, phi_j)
            v_inv += g_j * g_j * e_j * (1.0 - e_j)
            delta_sum += g_j * (score - e_j)
        v = 1.0 / v_inv

        # Step 4: delta, estimated improvement in rating.
        delta = v * delta_sum

        # Step 5: new volatility via the Illinois (regula falsi) algorithm.
        sigma_prime = self._new_volatility(phi, sigma, delta, v)

        # Step 6: update rating deviation to the pre-rating-period value.
        phi_star = math.sqrt(phi * phi + sigma_prime * sigma_prime)

        # Step 7: update phi and mu.
        phi_prime = 1.0 / math.sqrt(1.0 / (phi_star * phi_star) + 1.0 / v)
        mu_prime = mu + phi_prime * phi_prime * delta_sum

        return Glicko2Rating(
            rating=self._to_rating(mu_prime),
            rd=self._to_rd(phi_prime),
            vol=sigma_prime,
        )

    def _new_volatility(
        self, phi: float, sigma: float, delta: float, v: float
    ) -> float:
        a = math.log(sigma * sigma)
        tau = self.tau
        phi2 = phi * phi
        delta2 = delta * delta

        def f(x: float) -> float:
            ex = math.exp(x)
            num = ex * (delta2 - phi2 - v - ex)
            den = 2.0 * (phi2 + v + ex) ** 2
            return num / den - (x - a) / (tau * tau)

        # Initial bracket per Glickman.
        A = a
        if delta2 > phi2 + v:
            B = math.log(delta2 - phi2 - v)
        else:
            k = 1
            while f(a - k * tau) < 0:
                k += 1
            B = a - k * tau

        fA = f(A)
        fB = f(B)
        # Illinois algorithm.
        while abs(B - A) > self.epsilon:
            C = A + (A - B) * fA / (fB - fA)
            fC = f(C)
            if fC * fB <= 0:
                A = B
                fA = fB
            else:
                fA = fA / 2.0
            B = C
            fB = fC
        return math.exp(A / 2.0)


class RatingSystem:
    """Accumulate pairwise results and produce ratings per agent name."""

    def __init__(
        self,
        tau: float = 0.5,
        anchor: Optional[str] = None,
        anchor_rating: float = 1500.0,
    ):
        self.glicko = Glicko2(tau=tau)
        self.anchor = anchor
        self.anchor_rating = anchor_rating
        self._ratings: Dict[str, Glicko2Rating] = {}
        # Per-period buffer: agent -> list of (opponent_name, score).
        self._buffer: Dict[str, List[Tuple[str, float]]] = {}
        if anchor is not None:
            self._ratings[anchor] = Glicko2Rating(rating=anchor_rating)

    def _ensure(self, name: str) -> None:
        if name not in self._ratings:
            self._ratings[name] = Glicko2Rating()

    def add_result(self, agent_a: str, agent_b: str, score_a: float) -> None:
        """Record a game; score_a in {1, 0.5, 0} from agent_a's perspective."""
        self._ensure(agent_a)
        self._ensure(agent_b)
        self._buffer.setdefault(agent_a, []).append((agent_b, score_a))
        self._buffer.setdefault(agent_b, []).append((agent_a, 1.0 - score_a))

    def update(self) -> None:
        """Run a rating period over the buffered results, then clear it."""
        # Snapshot pre-period ratings so all updates use the same reference.
        snapshot = {name: Glicko2Rating(r.rating, r.rd, r.vol) for name, r in self._ratings.items()}
        new_ratings: Dict[str, Glicko2Rating] = {}
        for name, games in self._buffer.items():
            opponents = [(snapshot[opp], score) for opp, score in games]
            new_ratings[name] = self.glicko.rate(snapshot[name], opponents)
        # Apply updates.
        for name, rating in new_ratings.items():
            self._ratings[name] = rating
        # Agents that played no games this period: RD-only decay.
        for name, rating in snapshot.items():
            if name not in new_ratings:
                self._ratings[name] = self.glicko.rate(rating, [])
        # Re-anchor to keep the scale fixed.
        if self.anchor is not None:
            # Shift everyone together. Resetting only the anchor would change its
            # distance to the field and could rank a losing agent above it.
            shift = self.anchor_rating - self._ratings[self.anchor].rating
            for r in self._ratings.values():
                r.rating += shift
        self._buffer.clear()

    def ratings(self) -> Dict[str, Glicko2Rating]:
        return self._ratings

    def leaderboard(self) -> List[Tuple[str, float, float]]:
        rows = [(name, r.rating, r.rd) for name, r in self._ratings.items()]
        rows.sort(key=lambda x: x[1], reverse=True)
        return rows


def fit_elo(
    games: List[Tuple[str, str, float]],
    anchor: str,
    anchor_rating: float = 1000.0,
    prior_games: float = 1.0,
    iterations: int = 500,
) -> Dict[str, float]:
    """Joint maximum-likelihood Elo from ``(a, b, score_a)`` rows (Bradley-Terry).

    Order-independent, unlike a rating period, so a leaderboard can be rebuilt
    from any pile of result files. ``prior_games`` virtual draws per pairing keep
    a clean sweep finite.
    """
    score: Dict[str, float] = {}
    pairs: Dict[Tuple[str, str], float] = {}
    for a, b, s in games:
        score[a] = score.get(a, 0.0) + s
        score[b] = score.get(b, 0.0) + 1.0 - s
        key = (min(a, b), max(a, b))
        pairs[key] = pairs.get(key, 0.0) + 1.0
    for a, b in pairs:
        pairs[(a, b)] += prior_games
        score[a] += prior_games / 2
        score[b] += prior_games / 2
    if anchor not in score:
        raise ValueError(f"anchor {anchor!r} played no games")
    strength = dict.fromkeys(score, 1.0)
    for _ in range(iterations):
        denom = dict.fromkeys(score, 0.0)
        for (a, b), n in pairs.items():
            share = n / (strength[a] + strength[b])
            denom[a] += share
            denom[b] += share
        strength = {p: score[p] / denom[p] for p in score}
        mean = math.exp(sum(map(math.log, strength.values())) / len(strength))
        strength = {p: v / mean for p, v in strength.items()}
    base = strength[anchor]
    return {p: anchor_rating + 400 * math.log10(v / base) for p, v in strength.items()}
