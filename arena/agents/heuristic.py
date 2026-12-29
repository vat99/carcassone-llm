"""Heuristic agent: greedy score delta plus meeple economy (arena M3).

Still a one-ply lookahead like :class:`GreedyAgent`, but with two corrections to
greedy's blind spots:

* **Opponent awareness.** The opponent's immediate score delta on the same move
  is subtracted with weight ``OPP_WEIGHT`` so we mildly avoid handing them points
  (e.g. closing a feature they also occupy).

* **Meeple economy — the important one.** A feature scores when it *closes*, not
  when a meeple is placed, so the immediate score delta of a meeple placement is
  almost always 0. Pure greedy therefore places meeples essentially at random and
  a naive "prefer to pass" rule never claims features at all (worse than random).
  Instead we give an explicit *claim value* to placing a meeple on a fresh
  feature — larger for cities/roads (reliable, returnable) than for farmers
  (long-term, non-returnable bet) — and turn that reward negative once the
  remaining supply drops to ``LOW_MEEPLE_THRESHOLD`` so we stop over-committing
  late. Genuine immediate points (a placement that closes a feature now) still
  dominate because ``own_delta`` is added on top.

All weights are named module constants so the trade-offs are explicit and easy to
tune. Ties are broken with a seeded RNG.
"""
from __future__ import annotations

import random
from typing import List, Optional

from wingedsheep.carcassonne.carcassonne_game_state import CarcassonneGameState
from wingedsheep.carcassonne.objects.actions.action import Action
from wingedsheep.carcassonne.objects.actions.meeple_action import MeepleAction
from wingedsheep.carcassonne.objects.meeple_type import MeepleType

from arena.agents.base import Agent
from arena.core import engine

# --- Heuristic weights (documented, tunable) --------------------------------
#: How strongly to discount the opponent's immediate score delta.
OPP_WEIGHT = 0.5
#: Claim value for occupying a fresh city/road/monastery with a normal meeple.
CLAIM_CITY_ROAD = 2.0
#: Claim value for a farmer — a long-term, non-returnable bet, so worth less.
CLAIM_FARM = 0.5
#: Remaining meeple supply at or below which committing a meeple is penalized.
LOW_MEEPLE_THRESHOLD = 2
#: Penalty subtracted from a claim when the remaining supply is low (turns the
#: claim negative so we stop spending our last meeples cheaply).
MEEPLE_PENALTY = 3.0

_FARMER_TYPES = {MeepleType.FARMER, MeepleType.BIG_FARMER}


class HeuristicAgent(Agent):
    """Greedy score delta plus a meeple-economy claim heuristic."""

    def __init__(self, seed: Optional[int] = None, name: str = "heuristic"):
        super().__init__(name=name)
        self._seed = seed
        self._rng = random.Random(seed)

    def reset(self) -> None:
        super().reset()
        if self._seed is not None:
            self._rng = random.Random(self._seed)

    def _score(
        self,
        state: CarcassonneGameState,
        action: Action,
        player: int,
        opponent: int,
        base: List[int],
    ) -> float:
        after = engine.apply_action(state, action)
        after_scores = engine.scores(after)
        own_delta = after_scores[player] - base[player]
        opp_delta = after_scores[opponent] - base[opponent]
        value = own_delta - OPP_WEIGHT * opp_delta

        # Meeple economy: reward claiming a fresh feature, scaled by supply.
        if isinstance(action, MeepleAction) and not action.remove:
            claim = CLAIM_FARM if action.meeple_type in _FARMER_TYPES else CLAIM_CITY_ROAD
            if state.meeples[player] <= LOW_MEEPLE_THRESHOLD:
                claim -= MEEPLE_PENALTY
            value += claim

        return value

    def act(self, state: CarcassonneGameState, legal_actions: List[Action]) -> Action:
        player = engine.current_player(state)
        opponent = (player + 1) % state.players
        base = engine.scores(state)
        values = [
            self._score(state, a, player, opponent, base) for a in legal_actions
        ]
        best = max(values)
        candidates = [a for a, v in zip(legal_actions, values) if v == best]
        action = self._rng.choice(candidates)
        self.last_meta = {"root_legal": len(legal_actions), "best_value": best}
        return action
