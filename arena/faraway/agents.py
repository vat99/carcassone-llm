"""Faraway baselines. Every agent sees only a ``View`` and the legal cards."""
from __future__ import annotations

import random
from typing import List

from arena.faraway import engine as fw
from arena.faraway.cards import REGIONS, SANCTUARIES


class FarawayAgent:
    name = "agent"

    def __init__(self, name=None, seed: int = 0):
        self.name = name or self.name
        self._seed = seed
        self.reset()

    def reset(self) -> None:
        self.rng = random.Random(self._seed)
        self.last_meta = {}

    def meta(self) -> dict:
        return self.last_meta

    def act(self, view: fw.View, legal: List[int]) -> int:
        raise NotImplementedError


class RandomFaraway(FarawayAgent):
    name = "random"

    def act(self, view, legal):
        return self.rng.choice(legal)


def _with(view: fw.View, action: int):
    """(tableau, sanctuaries) after the action, treating a market pick as played next."""
    tableau, extra = list(view.tableaus[view.me]), list(view.sanctuaries[view.me])
    (extra if view.phase == fw.SANCTUARY else tableau).append(action)
    return tableau, extra


class GreedyFaraway(FarawayAgent):
    """Maximise the score as if the game ended right after this card."""

    name = "greedy"

    def value(self, view, action) -> float:
        return fw.score(*_with(view, action))

    def act(self, view, legal):
        values = {a: self.value(view, a) for a in legal}
        best = max(values.values())
        return self.rng.choice([a for a in legal if values[a] == best])


class HeuristicFaraway(GreedyFaraway):
    """Greedy, plus credit for icons and for number order (which finds sanctuaries)."""

    name = "heuristic"
    ICON = 1.0
    CLUE = 1.5
    ASCEND = 3.0

    def value(self, view, action):
        left = fw.ROUNDS - len(view.tableaus[view.me])
        deck = SANCTUARIES if view.phase == fw.SANCTUARY else REGIONS
        card = deck[action]
        v = super().value(view, action)
        v += self.ICON * sum(card.icons[6:]) + self.CLUE * card.clues * left / fw.ROUNDS
        if view.phase == fw.PLAY and view.tableaus[view.me]:
            last = view.tableaus[view.me][-1]
            if action > last:
                # A small step up finds a sanctuary and leaves room for the next one.
                v += self.ASCEND * (1 - (action - last) / 68)
        return v


class MonteCarloFaraway(FarawayAgent):
    """Flat Monte Carlo over random deals of the hidden cards.

    Each simulation deals the unseen cards at random, plays every candidate in
    that same deal (common random numbers), finishes the game with quick
    playouts and averages the final margin. The candidates share their deals, so
    they are compared on equal luck.
    """

    def __init__(self, sims: int = 100, name=None, seed: int = 0, greedy_share: float = 0.5):
        self.sims = sims
        self.greedy_share = greedy_share
        super().__init__(name or f"mc{sims}", seed)

    def _playout(self, s: fw.State, rng: random.Random) -> None:
        while s.phase != fw.OVER:
            legal = fw.legal_actions(s)
            if len(legal) > 1 and rng.random() < self.greedy_share:
                p = s.to_act
                tableau, extra = s.tableaus[p], s.sanctuaries[p]
                if s.phase == fw.SANCTUARY:
                    action = max(legal, key=lambda a: fw.score(tableau, extra + [a]))
                else:
                    action = max(legal, key=lambda a: fw.score(tableau + [a], extra))
            else:
                action = rng.choice(legal)
            fw.advance(s, action)

    def values(self, view: fw.View, legal: List[int]) -> dict:
        """Mean final margin over the best opponent, for each legal card."""
        total = dict.fromkeys(legal, 0.0)
        for _ in range(self.sims):
            deal, seed = view.determinize(self.rng), self.rng.random()
            for a in legal:
                s = fw.advance(deal.copy(), a, player=view.me)
                self._playout(s, random.Random(seed))
                points = fw.scores(s)
                mine = points.pop(view.me)
                total[a] += mine - max(points)
        return {a: t / self.sims for a, t in total.items()}

    def act(self, view, legal):
        if len(legal) == 1:
            return legal[0]
        values = self.values(view, legal)
        return max(legal, key=lambda a: (values[a], -a))


def make_agent(name: str, seed: int = 0) -> FarawayAgent:
    simple = {c.name: c for c in (RandomFaraway, GreedyFaraway, HeuristicFaraway)}
    if name in simple:
        return simple[name](seed=seed)
    if name.startswith("mc") and name[2:].isdigit():
        return MonteCarloFaraway(int(name[2:]), seed=seed)
    raise ValueError(f"unknown Faraway agent: {name}")
