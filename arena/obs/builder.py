"""Build config-driven observations from a game state (arena M6).

Given a state, its legal actions, and a :class:`~arena.obs.configs.HarnessConfig`,
:func:`build_observation` produces a prompt-ready text block plus a structured,
stably-indexed candidate list. An LLM agent replies with a candidate *index*;
that index maps back to a concrete engine action via the ``candidates`` order.

Design notes / approximations:

* Move annotation is computed by a **one-ply apply** (the same myopic lookahead
  the greedy/heuristic agents use). ``score_delta`` is the acting player's
  immediate change in ``state.scores`` after the move; the engine folds feature
  scoring into ``scores`` as features close, so a positive delta means the move
  closed (or advanced the scoring of) a feature the player occupies.
* ``completes_feature`` is a **proxy**: ``score_delta > 0``. The engine does not
  expose a cheap "this move closed feature X" signal here, and a positive score
  delta is caused by feature completion in the base game (running totals only
  change when features close), so it is a faithful, cheap stand-in.
* The FEATURE_CENTRIC board rendering approximates "open features" by the placed
  meeples (each placed meeple sits on a feature the owner is contesting); it does
  not run a full feature-graph analysis. This is documented inline.

All engine ``apply_action`` calls are wrapped in ``redirect_stdout`` because the
underlying engine prints scoring chatter to stdout.
"""
from __future__ import annotations

import contextlib
import io
from collections import Counter
from typing import Any, Dict, List

from wingedsheep.carcassonne.carcassonne_game_state import CarcassonneGameState
from wingedsheep.carcassonne.objects.actions.action import Action
from wingedsheep.carcassonne.objects.actions.pass_action import PassAction

from arena.core import engine
from arena.core.encoding import action_descriptor, action_id, action_label
from arena.obs.configs import (
    BoardEncoding,
    CandidatePruning,
    DeckKnowledge,
    HarnessConfig,
    MoveAnnotation,
    ReasoningStructure,
    TurnDecomposition,
)


# --- Move annotation --------------------------------------------------------
def _apply_quiet(state: CarcassonneGameState, action: Action) -> CarcassonneGameState:
    """Apply an action while swallowing the engine's stdout scoring chatter."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        return engine.apply_action(state, action)


def annotate_action(state: CarcassonneGameState, action: Action) -> Dict[str, Any]:
    """Return a per-action annotation dict via a one-ply apply.

    Always returns the full annotation (it is all derivable from the single
    applied state, so computing it costs nothing extra):

    * ``action_id`` / ``label`` - stable id and human label.
    * ``score_delta``           - acting player's immediate score change.
    * ``opponent_delta``        - the opponent's immediate score change.
    * ``meeples_left_after``    - acting player's remaining meeple supply after.
    * ``completes_feature``     - proxy: ``score_delta > 0`` (see module docstring).

    :func:`build_observation` decides which of these to *surface* per the
    config's ``move_annotation`` axis; this function itself is config-agnostic.
    """
    player = engine.current_player(state)
    opponent = (player + 1) % state.players
    base = engine.scores(state)
    try:
        after = _apply_quiet(state, action)
        after_scores = engine.scores(after)
        score_delta = after_scores[player] - base[player]
        opponent_delta = after_scores[opponent] - base[opponent]
        meeples_left_after = after.meeples[player]
    except Exception:
        # Robustness: never let a single odd action break observation building.
        score_delta = 0
        opponent_delta = 0
        meeples_left_after = state.meeples[player]
    return {
        "action_id": action_id(action),
        "label": action_label(action),
        "score_delta": int(score_delta),
        "opponent_delta": int(opponent_delta),
        "meeples_left_after": int(meeples_left_after),
        "completes_feature": bool(score_delta > 0),
    }


def _annotation_for_config(
    full: Dict[str, Any], config: HarnessConfig
) -> Dict[str, Any]:
    """Project a full annotation down to the fields the config surfaces."""
    if config.move_annotation == MoveAnnotation.NONE:
        return {}
    if config.move_annotation == MoveAnnotation.SCORE_DELTA:
        return {"score_delta": full["score_delta"]}
    # FULL
    return {
        "score_delta": full["score_delta"],
        "opponent_delta": full["opponent_delta"],
        "meeples_left_after": full["meeples_left_after"],
        "completes_feature": full["completes_feature"],
    }


# --- Candidate pruning ------------------------------------------------------
def prune_candidates(
    state: CarcassonneGameState,
    legal_actions: List[Action],
    config: HarnessConfig,
) -> List[Action]:
    """Return the candidate subset the config exposes to the agent.

    * ``ALL``   - every legal action, in the engine's order.
    * ``TOP_K`` - the ``config.top_k`` actions with the highest cheap heuristic
      value (``score_delta`` desc, ties broken stably by ``action_id`` asc).

    Invariants: always returns at least one action, and if any ``PassAction`` is
    legal it is always kept in the returned set (so an agent can never be denied
    the option to pass). A kept pass is *in addition* to the top-k, so the
    result length is at most ``top_k + 1``.
    """
    if not legal_actions:
        return []
    if config.candidate_pruning == CandidatePruning.ALL:
        return list(legal_actions)

    # TOP_K: rank by a cheap one-ply heuristic, stable tie-break on action_id.
    scored = []
    for a in legal_actions:
        ann = annotate_action(state, a)
        scored.append((a, ann["score_delta"], ann["action_id"]))
    scored.sort(key=lambda t: (-t[1], t[2]))
    selected = [t[0] for t in scored[: max(1, config.top_k)]]

    # Always keep a legal pass, even if it did not make the top-k.
    selected_ids = {action_id(a) for a in selected}
    for a in legal_actions:
        if isinstance(a, PassAction) and action_id(a) not in selected_ids:
            selected.append(a)
            selected_ids.add(action_id(a))

    if not selected:
        selected = [legal_actions[0]]
    return selected


# --- Board rendering --------------------------------------------------------
_TILE_MARKERS = (
    # (substring in tile.description, single-char class marker)
    ("chapel", "M"),  # Monastery / cloister
    ("city", "C"),
    ("road", "R"),
    ("crossroads", "R"),
)


def _tile_marker(description: str) -> str:
    d = description.lower()
    for needle, marker in _TILE_MARKERS:
        if needle in d:
            return marker
    return "G"  # grass / other


def _placed_cells(state: CarcassonneGameState):
    """Yield ``(row, col, tile)`` for every placed tile."""
    for r, row in enumerate(state.board):
        for c, tile in enumerate(row):
            if tile is not None:
                yield r, c, tile


def _frontier_cells(state: CarcassonneGameState) -> set:
    """Empty cells that are the target of some legal tile placement.

    Only meaningful in the TILES phase (in the MEEPLES phase there are no tile
    actions, so the frontier is empty). Cheap: reads action descriptors, no
    engine apply.
    """
    frontier = set()
    for a in engine.legal_actions(state):
        d = action_descriptor(a)
        if d.get("kind") == "tile":
            frontier.add((d["row"], d["col"]))
    return frontier


def _render_ascii_grid(state: CarcassonneGameState) -> str:
    placed = list(_placed_cells(state))
    if not placed:
        return "(empty board)"
    rows = [r for r, _, _ in placed]
    cols = [c for _, c, _ in placed]
    r0, r1 = min(rows), max(rows)
    c0, c1 = min(cols), max(cols)

    placed_map = {(r, c): tile for r, c, tile in placed}
    frontier = _frontier_cells(state)
    # Grow the crop by one ring so frontier cells adjacent to the tiles show.
    fr_rows = [r for (r, c) in frontier]
    fr_cols = [c for (r, c) in frontier]
    if fr_rows:
        r0 = min(r0, min(fr_rows))
        r1 = max(r1, max(fr_rows))
    if fr_cols:
        c0 = min(c0, min(fr_cols))
        c1 = max(c1, max(fr_cols))

    header = f"Board (crop origin row0={r0}, col0={c0}; '.'=legal empty frontier, ' '=off-board/blocked):"
    # Column ruler (last digit of absolute column index).
    col_ruler = "     " + "".join(str(c % 10) for c in range(c0, c1 + 1))
    lines = [header, col_ruler]
    for r in range(r0, r1 + 1):
        cells = []
        for c in range(c0, c1 + 1):
            if (r, c) in placed_map:
                cells.append(_tile_marker(placed_map[(r, c)].description))
            elif (r, c) in frontier:
                cells.append(".")
            else:
                cells.append(" ")
        lines.append(f"r{r:>3} {''.join(cells)}")
    lines.append("legend: C=city R=road M=monastery G=grass/other")
    return "\n".join(lines)


def _render_coord_list(state: CarcassonneGameState) -> str:
    placed = sorted(_placed_cells(state), key=lambda t: (t[0], t[1]))
    if not placed:
        return "(no tiles placed)"
    lines = ["Placed tiles (row,col): description rotN"]
    for r, c, tile in placed:
        lines.append(f"  ({r},{c}): {tile.description} rot{tile.turns % 4}")
    return "\n".join(lines)


def _render_feature_centric(state: CarcassonneGameState) -> str:
    """Feature-oriented summary.

    Approximation: "open features" are approximated by the set of placed
    meeples (each placed meeple marks a feature its owner is contesting); this
    does not build the full feature graph. The tile-in-hand's features are read
    directly off the tile geometry.
    """
    lines = ["Feature-centric view (approximate; open features ~= placed meeples):"]

    # Per-player placed meeples.
    for player, meeples in enumerate(state.placed_meeples):
        if not meeples:
            lines.append(f"  Player {player}: no meeples on the board")
            continue
        by_type = Counter(mp.meeple_type.value for mp in meeples)
        type_summary = ", ".join(f"{n}x {t}" for t, n in sorted(by_type.items()))
        lines.append(f"  Player {player}: {len(meeples)} meeples on board ({type_summary})")
        for mp in sorted(
            meeples,
            key=lambda m: (
                m.coordinate_with_side.coordinate.row,
                m.coordinate_with_side.coordinate.column,
                m.coordinate_with_side.side.value,
            ),
        ):
            cws = mp.coordinate_with_side
            lines.append(
                f"      {mp.meeple_type.value} @ "
                f"({cws.coordinate.row},{cws.coordinate.column}) {cws.side.value}"
            )

    # Tile in hand / just placed: describe its feature geometry.
    tile = state.next_tile
    if tile is not None:
        feats = []
        city_sides = sorted(s.value for s in tile.get_city_sides())
        road_ends = sorted(s.value for s in tile.get_road_ends())
        if city_sides:
            feats.append(f"city sides: {', '.join(city_sides)}")
        if road_ends:
            feats.append(f"road ends: {', '.join(road_ends)}")
        if getattr(tile, "chapel", False):
            feats.append("monastery")
        if getattr(tile, "shield", False):
            feats.append("shield")
        if getattr(tile, "farms", ()):
            feats.append(f"{len(tile.farms)} farm segment(s)")
        feat_str = "; ".join(feats) if feats else "grass only"
        lines.append(f"  Current tile '{tile.description}' features: {feat_str}")

    return "\n".join(lines)


def render_board(state: CarcassonneGameState, encoding: BoardEncoding) -> str:
    """Render the board as text per the requested :class:`BoardEncoding`."""
    encoding = BoardEncoding(encoding)
    if encoding == BoardEncoding.ASCII_GRID:
        return _render_ascii_grid(state)
    if encoding == BoardEncoding.COORD_LIST:
        return _render_coord_list(state)
    return _render_feature_centric(state)


# --- Deck knowledge ---------------------------------------------------------
def _render_deck_counts(state: CarcassonneGameState) -> str:
    counts = Counter(t.description for t in state.deck)
    if not counts:
        return "Remaining deck: empty."
    total = sum(counts.values())
    lines = [f"Remaining deck: {total} tiles, counts by type:"]
    for desc, n in sorted(counts.items()):
        lines.append(f"  {n:>2}x {desc}")
    return "\n".join(lines)


# --- Reasoning-structure instruction ---------------------------------------
def _instruction_line(config: HarnessConfig) -> str:
    rs = config.reasoning_structure
    if rs == ReasoningStructure.DIRECT:
        return "Reply with the index of your chosen move."
    if rs == ReasoningStructure.COT:
        return (
            "Think step by step, then give the index. "
            "Reply with the index of your chosen move."
        )
    # PROPOSE_3_THEN_RANK
    return (
        "Propose your top 3 candidate indices, then pick the best. "
        "Reply with the index of your chosen move."
    )


# --- Top-level observation --------------------------------------------------
def build_observation(
    state: CarcassonneGameState,
    legal_actions: List[Action],
    config: HarnessConfig,
) -> Dict[str, Any]:
    """Build a full, prompt-ready observation for ``state`` under ``config``.

    Returns a dict with a ``text`` block (what the model reads) and a
    ``candidates`` list whose **order is the stable index mapping**: the model
    replies with an index ``i`` and ``candidates[i]["action_id"]`` identifies the
    chosen engine action.
    """
    player = engine.current_player(state)
    phase = engine.phase(state)
    scores = engine.scores(state)

    candidates_actions = prune_candidates(state, legal_actions, config)

    # Structured candidate list (stable order == index mapping).
    candidates: List[Dict[str, Any]] = []
    for index, action in enumerate(candidates_actions):
        full = annotate_action(state, action)
        entry: Dict[str, Any] = {
            "index": index,
            "action_id": full["action_id"],
            "label": full["label"],
        }
        entry.update(_annotation_for_config(full, config))
        candidates.append(entry)

    # --- Assemble the text block --------------------------------------------
    parts: List[str] = []
    parts.append(render_board(state, config.board_encoding))
    parts.append("")

    tile_desc = "none" if state.next_tile is None else state.next_tile.description
    parts.append(
        f"Turn: player {player} to act ({phase.value} phase). "
        f"Current tile: {tile_desc}."
    )
    parts.append(
        "Scores: "
        + ", ".join(f"P{i}={s}" for i, s in enumerate(scores))
        + " | Meeples left: "
        + ", ".join(f"P{i}={m}" for i, m in enumerate(state.meeples))
    )

    if config.turn_decomposition == TurnDecomposition.TILE_THEN_MEEPLE:
        step = "tile placement" if phase.value == "tiles" else "meeple placement"
        parts.append(f"Decomposed turn: this call decides the {step} sub-step only.")

    if config.deck_knowledge == DeckKnowledge.REMAINING_COUNTS:
        parts.append("")
        parts.append(_render_deck_counts(state))

    # Candidate move list.
    parts.append("")
    parts.append(f"Candidate moves ({len(candidates)} of {len(legal_actions)} legal):")
    for entry in candidates:
        line = f"  [{entry['index']}] {entry['label']}"
        ann_bits = []
        if "score_delta" in entry:
            ann_bits.append(f"score_delta={entry['score_delta']:+d}")
        if "opponent_delta" in entry:
            ann_bits.append(f"opp_delta={entry['opponent_delta']:+d}")
        if "meeples_left_after" in entry:
            ann_bits.append(f"meeples_after={entry['meeples_left_after']}")
        if "completes_feature" in entry:
            ann_bits.append(f"completes={entry['completes_feature']}")
        if ann_bits:
            line += "  (" + ", ".join(ann_bits) + ")"
        parts.append(line)

    parts.append("")
    parts.append(_instruction_line(config))

    text = "\n".join(parts)

    return {
        "text": text,
        "candidates": candidates,
        "config_id": config.config_id,
        "phase": phase.value,
        "current_player": player,
        "n_legal": len(legal_actions),
        "n_candidates": len(candidates),
    }
