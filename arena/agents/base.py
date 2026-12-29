"""Agent interface shared by every policy (arena M3/M5).

An agent maps ``(state, legal_actions) -> chosen action``. Agents may attach
per-decision metadata to ``self.last_meta`` (token counts, latency, whether a
repair/fallback fired, ...); the tournament runner logs whatever it finds there
into the JSONL trace, so LLM agents get rich records for free while cheap agents
stay trivial.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from wingedsheep.carcassonne.carcassonne_game_state import CarcassonneGameState
from wingedsheep.carcassonne.objects.actions.action import Action


class Agent:
    #: Stable identifier used in ratings, traces, and cache keys.
    name: str = "agent"

    #: Populated by ``act`` with per-decision metadata (optional).
    last_meta: Optional[Dict[str, Any]]

    def __init__(self, name: Optional[str] = None):
        if name is not None:
            self.name = name
        self.last_meta = None

    def reset(self) -> None:
        """Hook called at the start of each game. Override if stateful."""
        self.last_meta = None

    def act(self, state: CarcassonneGameState, legal_actions: List[Action]) -> Action:
        raise NotImplementedError

    # Convenience so callers can always read a dict.
    def meta(self) -> Dict[str, Any]:
        return self.last_meta or {}
