"""Environment interface shared by every adapter (arena M1/M3).

An ``Env`` is a stateful driver around the immutable engine states: it holds the
"current" state and exposes the standard RL-ish surface the agents and runner are
written against — ``reset / observe / legal_actions / step / result``. The local
headless simulator (``adapters/local.py``) is the reference implementation; the
replay reader (M2) and any live adapter (M9) implement the same interface so that
agents and the tournament harness are adapter-agnostic.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from wingedsheep.carcassonne.carcassonne_game_state import CarcassonneGameState
from wingedsheep.carcassonne.objects.actions.action import Action


class Env(ABC):
    @abstractmethod
    def reset(self, seed: int) -> CarcassonneGameState:
        """Start a fresh game for ``seed`` and return the initial state."""

    @abstractmethod
    def observe(self) -> CarcassonneGameState:
        """Return the current engine state (the canonical observation source)."""

    @abstractmethod
    def legal_actions(self) -> List[Action]:
        """Legal actions in the current state."""

    @abstractmethod
    def step(self, action: Action) -> CarcassonneGameState:
        """Apply ``action`` to the current state and return the new state."""

    @abstractmethod
    def is_terminal(self) -> bool:
        """True once the game is over."""

    @abstractmethod
    def current_player(self) -> int:
        """Index of the player to act in the current state."""

    @abstractmethod
    def result(self) -> List[float]:
        """Per-player result (1.0 win / 0.5 draw / 0.0 loss). Terminal only."""
