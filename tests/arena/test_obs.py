"""Tests for the config-driven observation layer (arena M6)."""
from __future__ import annotations

import contextlib
import io
import random

import pytest

from arena.core import engine
from arena.core.encoding import action_id
from arena.obs.builder import (
    annotate_action,
    build_observation,
    prune_candidates,
    render_board,
)
from arena.obs.configs import (
    BoardEncoding,
    CandidatePruning,
    DeckKnowledge,
    HarnessConfig,
    MoveAnnotation,
    PRESETS,
    ReasoningStructure,
    TurnDecomposition,
)


# --- Fixtures ---------------------------------------------------------------
def _midgame_state(seed: int = 1, moves: int = 15):
    """Play ~`moves` random moves from a seeded new game, suppressing engine stdout."""
    rng = random.Random(seed)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        state = engine.new_game(seed=seed)
        for _ in range(moves):
            legal = engine.legal_actions(state)
            if not legal:
                break
            action = rng.choice(legal)
            state = engine.apply_action(state, action)
    return state


@pytest.fixture(scope="module")
def midgame():
    return _midgame_state(seed=1, moves=15)


# --- HarnessConfig identity / serialization ---------------------------------
def test_config_id_stable_across_construction():
    a = HarnessConfig()
    b = HarnessConfig()
    assert a.config_id == b.config_id
    # Rebuilding with explicit defaults yields the same id.
    c = HarnessConfig(
        board_encoding=BoardEncoding.COORD_LIST,
        deck_knowledge=DeckKnowledge.NONE,
        move_annotation=MoveAnnotation.SCORE_DELTA,
        candidate_pruning=CandidatePruning.ALL,
        top_k=16,
        turn_decomposition=TurnDecomposition.SINGLE_CALL,
        reasoning_structure=ReasoningStructure.DIRECT,
    )
    assert c.config_id == a.config_id


def test_config_id_differs_per_field():
    base = HarnessConfig()
    variations = [
        HarnessConfig(board_encoding=BoardEncoding.ASCII_GRID),
        HarnessConfig(deck_knowledge=DeckKnowledge.REMAINING_COUNTS),
        HarnessConfig(move_annotation=MoveAnnotation.FULL),
        HarnessConfig(candidate_pruning=CandidatePruning.TOP_K),
        HarnessConfig(turn_decomposition=TurnDecomposition.TILE_THEN_MEEPLE),
        HarnessConfig(reasoning_structure=ReasoningStructure.COT),
    ]
    ids = {base.config_id}
    for v in variations:
        assert v.config_id != base.config_id
        ids.add(v.config_id)
    # All distinct.
    assert len(ids) == len(variations) + 1


def test_config_id_reflects_top_k():
    a = HarnessConfig(candidate_pruning=CandidatePruning.TOP_K, top_k=8)
    b = HarnessConfig(candidate_pruning=CandidatePruning.TOP_K, top_k=16)
    assert a.config_id != b.config_id


def test_to_from_dict_round_trip():
    for cfg in list(PRESETS.values()) + [HarnessConfig(top_k=3)]:
        restored = HarnessConfig.from_dict(cfg.to_dict())
        assert restored == cfg
        assert restored.config_id == cfg.config_id


def test_from_dict_accepts_raw_strings():
    cfg = HarnessConfig.from_dict(
        {
            "board_encoding": "ascii_grid",
            "deck_knowledge": "remaining_counts",
            "move_annotation": "full",
            "candidate_pruning": "top_k",
            "top_k": 5,
            "turn_decomposition": "tile_then_meeple",
            "reasoning_structure": "cot",
        }
    )
    assert cfg.board_encoding == BoardEncoding.ASCII_GRID
    assert cfg.top_k == 5


def test_all_presets_present():
    for name in ("minimal", "rich", "baseline_v0"):
        assert name in PRESETS
        assert isinstance(PRESETS[name], HarnessConfig)


# --- annotate_action --------------------------------------------------------
def test_annotate_action_score_delta_matches_recompute(midgame):
    state = midgame
    player = engine.current_player(state)
    base = engine.scores(state)
    for action in engine.legal_actions(state):
        ann = annotate_action(state, action)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            after = engine.apply_action(state, action)
        expected = engine.scores(after)[player] - base[player]
        assert ann["score_delta"] == expected
        assert ann["action_id"] == action_id(action)
        # Full fields always present and well-typed.
        assert isinstance(ann["opponent_delta"], int)
        assert isinstance(ann["meeples_left_after"], int)
        assert ann["completes_feature"] == (expected > 0)


# --- render_board -----------------------------------------------------------
def test_render_board_all_encodings(midgame):
    for enc in BoardEncoding:
        text = render_board(midgame, enc)
        assert isinstance(text, str)
        assert text.strip() != ""


# --- prune_candidates -------------------------------------------------------
def test_prune_all_returns_everything(midgame):
    legal = engine.legal_actions(midgame)
    cfg = HarnessConfig(candidate_pruning=CandidatePruning.ALL)
    pruned = prune_candidates(midgame, legal, cfg)
    assert len(pruned) == len(legal)


def test_prune_top_k_caps_and_keeps_pass(midgame):
    legal = engine.legal_actions(midgame)
    cfg = HarnessConfig(candidate_pruning=CandidatePruning.TOP_K, top_k=3)
    pruned = prune_candidates(midgame, legal, cfg)
    assert 1 <= len(pruned) <= cfg.top_k + 1  # +1 for a preserved pass
    from wingedsheep.carcassonne.objects.actions.pass_action import PassAction

    if any(isinstance(a, PassAction) for a in legal):
        assert any(isinstance(a, PassAction) for a in pruned)


# --- build_observation across all presets -----------------------------------
def test_build_observation_all_presets(midgame):
    state = midgame
    legal = engine.legal_actions(state)
    legal_ids = {action_id(a) for a in legal}
    assert legal, "expected a non-terminal mid-game state with legal actions"

    for name, cfg in PRESETS.items():
        obs = build_observation(state, legal, cfg)

        assert obs["text"].strip() != "", f"{name}: empty text"
        assert obs["candidates"], f"{name}: no candidates"
        assert obs["config_id"] == cfg.config_id
        assert obs["current_player"] == engine.current_player(state)
        assert obs["n_legal"] == len(legal)
        assert obs["n_candidates"] == len(obs["candidates"])
        assert obs["n_candidates"] <= obs["n_legal"]

        # Every candidate index maps to a real legal action id, and indices are
        # exactly 0..n-1 in order (the stable reply-index mapping).
        for i, cand in enumerate(obs["candidates"]):
            assert cand["index"] == i
            assert cand["action_id"] in legal_ids

        # TOP_K pruning caps at top_k (+1 for a possibly preserved pass).
        if cfg.candidate_pruning == CandidatePruning.TOP_K:
            assert obs["n_candidates"] <= cfg.top_k + 1

        # The reasoning-structure instruction shows up in the text.
        assert "index" in obs["text"].lower()


def test_build_observation_deck_knowledge_toggles_text(midgame):
    legal = engine.legal_actions(midgame)
    with_deck = build_observation(
        midgame,
        legal,
        HarnessConfig(deck_knowledge=DeckKnowledge.REMAINING_COUNTS),
    )
    without_deck = build_observation(
        midgame, legal, HarnessConfig(deck_knowledge=DeckKnowledge.NONE)
    )
    assert "Remaining deck" in with_deck["text"]
    assert "Remaining deck" not in without_deck["text"]
