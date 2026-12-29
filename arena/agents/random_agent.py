"""Uniform-random baseline agent (arena M3).

Picks a legal action uniformly at random using its own seeded RNG, so a run is
reproducible given the seed. This is the weakest reference opponent and the
control every other agent is measured against.
"""
from __future__ import annotations

import random
from typing import List, Optional

from wingedsheep.carcassonne.carcassonne_game_state import CarcassonneGameState
from wingedsheep.carcassonne.objects.actions.action import Action

from arena.agents.base import Agent


class RandomAgent(Agent):
    """Chooses a uniform-random legal action."""

    def __init__(self, seed: Optional[int] = None, name: str = "random"):
        super().__init__(name=name)
        self._seed = seed
        self._rng = random.Random(seed)

    def reset(self) -> None:
        super().reset()
        # Reseed deterministically per game when a seed was provided, so replaying
        # the same game with the same agent reproduces its choices.
        if self._seed is not None:
            self._rng = random.Random(self._seed)

    def act(self, state: CarcassonneGameState, legal_actions: List[Action]) -> Action:
        action = self._rng.choice(legal_actions)
        self.last_meta = {"root_legal": len(legal_actions)}
        return action
