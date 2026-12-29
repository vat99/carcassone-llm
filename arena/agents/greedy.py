"""Greedy immediate-score agent (arena M3).

For every legal action it applies the action once and measures the acting
player's score delta, then plays the argmax (ties broken with a seeded RNG).
Because the engine folds feature scoring into ``state.scores`` as features close,
this naturally values completing roads, cities, and cloisters on the current
move. It is myopic: it never looks past the single move it is about to make.
"""
from __future__ import annotations

import random
from typing import List, Optional

from wingedsheep.carcassonne.carcassonne_game_state import CarcassonneGameState
from wingedsheep.carcassonne.objects.actions.action import Action

from arena.agents.base import Agent
from arena.core import engine


class GreedyAgent(Agent):
    """Maximizes the acting player's immediate score delta."""

    def __init__(self, seed: Optional[int] = None, name: str = "greedy"):
        super().__init__(name=name)
        self._seed = seed
        self._rng = random.Random(seed)

    def reset(self) -> None:
        super().reset()
        if self._seed is not None:
            self._rng = random.Random(self._seed)

    def _delta(
        self,
        state: CarcassonneGameState,
        action: Action,
        player: int,
        base: List[int],
    ) -> int:
        after = engine.apply_action(state, action)
        return engine.scores(after)[player] - base[player]

    def act(self, state: CarcassonneGameState, legal_actions: List[Action]) -> Action:
        player = engine.current_player(state)
        base = engine.scores(state)
        deltas = [self._delta(state, a, player, base) for a in legal_actions]
        best = max(deltas)
        candidates = [a for a, d in zip(legal_actions, deltas) if d == best]
        action = self._rng.choice(candidates)
        self.last_meta = {"root_legal": len(legal_actions), "best_delta": best}
        return action
