"""Thin functional wrapper over the wingedsheep engine (arena M1 core).

The arena never mutates a game state in place. Every transition returns a fresh
state object, which lets us treat states as immutable values for hashing,
position dedup, cache keys, and MCTS tree nodes.

The canonical ruleset (base game, 2 players, farmers on, abbots off, no river) is
frozen in ``RULES.md`` and exported here as the ``CANONICAL_*`` constants.
"""
from __future__ import annotations

import copy
import random
import threading
from typing import List, Optional

from wingedsheep.carcassonne.carcassonne_game_state import CarcassonneGameState
from wingedsheep.carcassonne.objects.actions.action import Action
from wingedsheep.carcassonne.objects.coordinate import Coordinate
from wingedsheep.carcassonne.objects.game_phase import GamePhase
from wingedsheep.carcassonne.tile_sets.supplementary_rules import SupplementaryRule
from wingedsheep.carcassonne.tile_sets.tile_sets import TileSet
from wingedsheep.carcassonne.utils.action_util import ActionUtil
from wingedsheep.carcassonne.utils.state_updater import StateUpdater

# --- Canonical ruleset (see RULES.md) ---------------------------------------
CANONICAL_TILE_SETS = [TileSet.BASE]
CANONICAL_SUPPLEMENTARY_RULES = [SupplementaryRule.FARMERS]
CANONICAL_PLAYERS = 2

# 72 base tiles: one is the fixed start tile, 71 are drawn (as on BGA).
BASE_DECK_SIZE = 72
DRAWN_TILES = BASE_DECK_SIZE - 1
START_TILE = "city_top_straight_road"
# BGA's board has no edge. 71 drawn tiles in a straight line cannot leave this one.
BOARD_SIZE = 2 * DRAWN_TILES + 5
START_POSITION = (BOARD_SIZE // 2, BOARD_SIZE // 2)

# The engine shuffles with the global ``random`` module. Without the lock, two
# games starting in different threads would disturb each other's deck.
_SHUFFLE_LOCK = threading.Lock()


def new_game(
    seed: Optional[int] = None,
    players: int = CANONICAL_PLAYERS,
    tile_sets=None,
    supplementary_rules=None,
) -> CarcassonneGameState:
    """Create a fresh, seeded canonical game state.

    The engine shuffles its deck using the global ``random`` module at
    construction time, so we seed it immediately before constructing to make the
    deck a pure function of ``seed``.
    """
    if tile_sets is None:
        tile_sets = CANONICAL_TILE_SETS
    if supplementary_rules is None:
        supplementary_rules = CANONICAL_SUPPLEMENTARY_RULES
    with _SHUFFLE_LOCK:
        if seed is not None:
            random.seed(seed)
        state = CarcassonneGameState(
            tile_sets=list(tile_sets),
            supplementary_rules=list(supplementary_rules),
            players=players,
            board_size=(BOARD_SIZE, BOARD_SIZE),
            starting_position=Coordinate(*START_POSITION),
        )
    if TileSet.BASE in tile_sets and TileSet.THE_RIVER not in tile_sets:
        _place_start_tile(state)
    return state


def _place_start_tile(state: CarcassonneGameState) -> None:
    """Put the start tile on the board before the first move, as BGA does."""
    tiles = [state.next_tile] + state.deck
    index = next(i for i, t in enumerate(tiles) if t.description == START_TILE)
    start = tiles.pop(index)
    state.board[START_POSITION[0]][START_POSITION[1]] = start
    state.next_tile, state.deck = tiles[0], tiles[1:]


def legal_actions(state: CarcassonneGameState) -> List[Action]:
    """All legal actions in ``state`` (tile placements, meeple placements, or pass)."""
    return ActionUtil.get_possible_actions(state)


def apply_action(state: CarcassonneGameState, action: Action) -> CarcassonneGameState:
    """Return a new state with ``action`` applied. Does not mutate ``state``.

    ``StateUpdater.apply_action`` already deep-copies internally, so the input
    state is left untouched.
    """
    return StateUpdater.apply_action(game_state=state, action=action)


def clone(state: CarcassonneGameState) -> CarcassonneGameState:
    """A defensive deep copy (cheap thanks to the engine's custom __deepcopy__)."""
    return copy.deepcopy(state)


def is_terminal(state: CarcassonneGameState) -> bool:
    return state.is_terminated()


def current_player(state: CarcassonneGameState) -> int:
    return state.current_player


def phase(state: CarcassonneGameState) -> GamePhase:
    return state.phase


def scores(state: CarcassonneGameState) -> List[int]:
    """Current scores (running totals; final scoring is folded in once terminal)."""
    return list(state.scores)


def result(state: CarcassonneGameState) -> List[float]:
    """Per-player game result once terminal: 1.0 win / 0.5 draw / 0.0 loss.

    Raises if called on a non-terminal state.
    """
    if not state.is_terminated():
        raise ValueError("result() called on a non-terminal state")
    final = list(state.scores)
    best = max(final)
    winners = [i for i, s in enumerate(final) if s == best]
    if len(winners) == 1:
        return [1.0 if i == winners[0] else 0.0 for i in range(len(final))]
    # Shared top score -> draw among the tied leaders, loss for the rest.
    return [0.5 if i in winners else 0.0 for i in range(len(final))]
