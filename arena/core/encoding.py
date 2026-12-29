"""Canonical serialization, stable hashing, and stable action IDs (arena M1 core).

Two hashes are provided, deliberately:

* ``state_hash`` covers the **full** state including the hidden deck order. Two
  states with equal ``state_hash`` are identical in every respect. This is the
  hash used for turn-by-turn replay conformance assertions (M2).

* ``position_hash`` covers only the **observable** position — board, meeples,
  scores, whose turn it is, the phase, the tile currently in hand, and the
  multiset of tiles still to come (counts by type, not order). Two states with
  equal ``position_hash`` are strategically identical even if the shuffled deck
  differs. This is the hash used for position dedup and reference-value / LLM
  response cache keys (M4/M5), where deck order must not matter.

Action IDs are stable strings derived from a canonical descriptor, so the same
logical move always maps to the same ID across processes and runs — the property
the trace store, cache, and validator all rely on.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from typing import Any, Dict, List

from wingedsheep.carcassonne.carcassonne_game_state import CarcassonneGameState
from wingedsheep.carcassonne.objects.actions.action import Action
from wingedsheep.carcassonne.objects.actions.meeple_action import MeepleAction
from wingedsheep.carcassonne.objects.actions.pass_action import PassAction
from wingedsheep.carcassonne.objects.actions.tile_action import TileAction


# --- Board / state serialization --------------------------------------------
def _placed_tiles(state: CarcassonneGameState) -> List[Dict[str, Any]]:
    out = []
    for row_index, row in enumerate(state.board):
        for col_index, tile in enumerate(row):
            if tile is None:
                continue
            out.append(
                {
                    "row": row_index,
                    "col": col_index,
                    "tile": tile.description,
                    "turns": tile.turns % 4,
                }
            )
    # Deterministic order regardless of scan order.
    out.sort(key=lambda d: (d["row"], d["col"]))
    return out


def _placed_meeples(state: CarcassonneGameState) -> List[Dict[str, Any]]:
    out = []
    for player, meeples in enumerate(state.placed_meeples):
        for mp in meeples:
            cws = mp.coordinate_with_side
            out.append(
                {
                    "player": player,
                    "type": mp.meeple_type.value,
                    "row": cws.coordinate.row,
                    "col": cws.coordinate.column,
                    "side": cws.side.value,
                }
            )
    out.sort(key=lambda d: (d["player"], d["row"], d["col"], d["side"], d["type"]))
    return out


def _remaining_tile_counts(state: CarcassonneGameState) -> Dict[str, int]:
    """Multiset of tile *types* still in the deck (order-independent)."""
    return dict(sorted(Counter(t.description for t in state.deck).items()))


def serialize(state: CarcassonneGameState, include_deck_order: bool = True) -> Dict[str, Any]:
    """Deterministic, JSON-able dict describing the state.

    With ``include_deck_order=True`` the exact deck sequence is included (full
    state, for conformance). With ``False`` only the order-independent multiset of
    remaining tiles is included (observable position).
    """
    doc: Dict[str, Any] = {
        "players": state.players,
        "current_player": state.current_player,
        "phase": state.phase.value,
        "scores": list(state.scores),
        "meeples": list(state.meeples),
        "abbots": list(state.abbots),
        "big_meeples": list(state.big_meeples),
        "next_tile": None if state.next_tile is None else state.next_tile.description,
        "board": _placed_tiles(state),
        "placed_meeples": _placed_meeples(state),
        "terminal": state.is_terminated(),
    }
    if include_deck_order:
        doc["deck"] = [t.description for t in state.deck]
    else:
        doc["remaining_tile_counts"] = _remaining_tile_counts(state)
    return doc


def _digest(doc: Dict[str, Any]) -> str:
    payload = json.dumps(doc, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def state_hash(state: CarcassonneGameState) -> str:
    """Full-state hash including hidden deck order (for replay conformance)."""
    return _digest(serialize(state, include_deck_order=True))


def position_hash(state: CarcassonneGameState) -> str:
    """Observable-position hash, deck-order independent (for dedup / cache keys)."""
    return _digest(serialize(state, include_deck_order=False))


# --- Action descriptors and stable IDs --------------------------------------
def action_descriptor(action: Action) -> Dict[str, Any]:
    """Canonical, JSON-able descriptor of an action.

    For tile placements this is the ``(row, col, rotation, tile)`` the plan calls
    for; for meeple placements it is ``(row, col, side, meeple_type, remove)``.
    """
    if isinstance(action, TileAction):
        return {
            "kind": "tile",
            "row": action.coordinate.row,
            "col": action.coordinate.column,
            "rotation": action.tile_rotations % 4,
            "tile": action.tile.description,
        }
    if isinstance(action, MeepleAction):
        cws = action.coordinate_with_side
        return {
            "kind": "meeple",
            "row": cws.coordinate.row,
            "col": cws.coordinate.column,
            "side": cws.side.value,
            "meeple_type": action.meeple_type.value,
            "remove": bool(action.remove),
        }
    if isinstance(action, PassAction):
        return {"kind": "pass"}
    raise TypeError(f"Unknown action type: {type(action)!r}")


def action_id(action: Action) -> str:
    """Short, stable ID for an action (12 hex chars of a canonical digest)."""
    desc = action_descriptor(action)
    payload = json.dumps(desc, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def action_label(action: Action) -> str:
    """Human-readable one-line label (used in prompts and traces)."""
    d = action_descriptor(action)
    if d["kind"] == "tile":
        return f"place {d['tile']} @ ({d['row']},{d['col']}) rot{d['rotation']}"
    if d["kind"] == "meeple":
        verb = "remove" if d["remove"] else "meeple"
        return f"{verb} {d['meeple_type']} @ ({d['row']},{d['col']}) {d['side']}"
    return "pass"
