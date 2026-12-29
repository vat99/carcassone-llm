"""Headless local simulator implementing the ``Env`` interface (arena M1/M3).

Wraps the wingedsheep engine without touching its tkinter visualiser, so it runs
in any environment. States are immutable; this env just tracks which state is
"current".
"""
from __future__ import annotations

from typing import List, Optional

from wingedsheep.carcassonne.carcassonne_game_state import CarcassonneGameState
from wingedsheep.carcassonne.objects.actions.action import Action

from arena.adapters.base import Env
from arena.core import engine


class LocalEnv(Env):
    def __init__(
        self,
        players: int = engine.CANONICAL_PLAYERS,
        tile_sets=None,
        supplementary_rules=None,
    ):
        self.players = players
        self.tile_sets = tile_sets
        self.supplementary_rules = supplementary_rules
        self._state: Optional[CarcassonneGameState] = None

    def reset(self, seed: int) -> CarcassonneGameState:
        self._state = engine.new_game(
            seed=seed,
            players=self.players,
            tile_sets=self.tile_sets,
            supplementary_rules=self.supplementary_rules,
        )
        return self._state

    def observe(self) -> CarcassonneGameState:
        self._require_state()
        return self._state

    def legal_actions(self) -> List[Action]:
        self._require_state()
        return engine.legal_actions(self._state)

    def step(self, action: Action) -> CarcassonneGameState:
        self._require_state()
        self._state = engine.apply_action(self._state, action)
        return self._state

    def is_terminal(self) -> bool:
        self._require_state()
        return engine.is_terminal(self._state)

    def current_player(self) -> int:
        self._require_state()
        return engine.current_player(self._state)

    def result(self) -> List[float]:
        self._require_state()
        return engine.result(self._state)

    def _require_state(self) -> None:
        if self._state is None:
            raise RuntimeError("Env.reset(seed) must be called before use")
