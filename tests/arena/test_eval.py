"""Tests for arena.eval: Glicko-2 ratings, SPRT, and M4 value-loss scoring."""
from __future__ import annotations

import math

import pytest

from arena.eval.rating import Glicko2, Glicko2Rating, RatingSystem
from arena.eval.sprt import SPRT
from arena.eval.value_loss import (
    suite_value_loss,
    top_move_agreement,
    value_loss,
)


# --------------------------------------------------------------------------
# Glicko-2
# --------------------------------------------------------------------------
def test_glicko_reference_example():
    """Reproduce Glickman's worked example (approximately)."""
    g = Glicko2(tau=0.5)
    player = Glicko2Rating(rating=1500.0, rd=200.0, vol=0.06)
    opponents = [
        (Glicko2Rating(1400.0, 30.0, 0.06), 1.0),
        (Glicko2Rating(1550.0, 100.0, 0.06), 0.0),
        (Glicko2Rating(1700.0, 300.0, 0.06), 0.0),
    ]
    new = g.rate(player, opponents)
    # Paper results: rating ~1464.06, rd ~151.52, vol ~0.05999.
    assert new.rating == pytest.approx(1464.05, abs=0.5)
    assert new.rd == pytest.approx(151.52, abs=0.5)
    assert new.vol == pytest.approx(0.05999, abs=1e-4)


def test_glicko_winner_gains_and_rd_drops():
    g = Glicko2(tau=0.5)
    player = Glicko2Rating()
    # Many wins vs equal-rated, moderately-certain opponents.
    opponents = [(Glicko2Rating(1500.0, 100.0, 0.06), 1.0) for _ in range(20)]
    new = g.rate(player, opponents)
    assert new.rating > 1500.0
    assert new.rd < player.rd


def test_glicko_no_games_only_inflates_rd():
    g = Glicko2()
    player = Glicko2Rating(rating=1600.0, rd=100.0, vol=0.06)
    new = g.rate(player, [])
    assert new.rating == pytest.approx(1600.0)
    assert new.rd > 100.0


def test_rating_system_winner_above_1500():
    rs = RatingSystem(tau=0.5)
    for _ in range(15):
        rs.add_result("A", "B", 1.0)  # A always beats B
    rs.update()
    ratings = rs.ratings()
    assert ratings["A"].rating > 1500.0
    assert ratings["B"].rating < 1500.0
    assert ratings["A"].rd < 350.0


def test_rating_system_anchor_stays_fixed():
    rs = RatingSystem(tau=0.5, anchor="ref", anchor_rating=1500.0)
    for _ in range(10):
        rs.add_result("A", "ref", 1.0)
    rs.update()
    ratings = rs.ratings()
    assert ratings["ref"].rating == pytest.approx(1500.0)
    assert ratings["A"].rating > 1500.0
    # A second period keeps the anchor pinned.
    for _ in range(10):
        rs.add_result("A", "ref", 1.0)
    rs.update()
    assert rs.ratings()["ref"].rating == pytest.approx(1500.0)


def test_leaderboard_sorted_desc():
    rs = RatingSystem()
    for _ in range(10):
        rs.add_result("strong", "weak", 1.0)
    rs.update()
    board = rs.leaderboard()
    names = [row[0] for row in board]
    assert names[0] == "strong"
    # Descending by rating.
    assert board[0][1] >= board[1][1]
    # Each row is (name, rating, rd).
    assert len(board[0]) == 3


# --------------------------------------------------------------------------
# SPRT
# --------------------------------------------------------------------------
def test_sprt_all_wins_accepts_h1():
    s = SPRT(p0=0.5, p1=0.55, alpha=0.05, beta=0.05)
    verdict = "continue"
    for _ in range(2000):
        verdict = s.update(1.0)
        if verdict != "continue":
            break
    assert verdict == "accept_h1"
    assert s.llr >= s.upper
    assert s.wins == s.n


def test_sprt_all_losses_accepts_h0():
    s = SPRT(p0=0.5, p1=0.55, alpha=0.05, beta=0.05)
    verdict = "continue"
    for _ in range(2000):
        verdict = s.update(0.0)
        if verdict != "continue":
            break
    assert verdict == "accept_h0"
    assert s.llr <= s.lower


def test_sprt_balanced_stays_continue():
    s = SPRT(p0=0.5, p1=0.55)
    # A balanced 50/50 stream should not trigger a decision quickly.
    for i in range(40):
        v = s.update(1.0 if i % 2 == 0 else 0.0)
    assert v == "continue"
    assert s.decision() == "continue"


def test_sprt_llr_updates_and_reset():
    s = SPRT()
    assert s.llr == 0.0
    s.update(1.0)
    assert s.llr > 0.0
    assert s.n == 1
    s.reset()
    assert s.llr == 0.0
    assert s.n == 0
    assert s.wins == 0.0


def test_sprt_draw_is_half():
    s = SPRT()
    s.update(0.5)
    # A draw's LLR increment is the average of a win and a loss increment.
    expected = 0.5 * (s._win_inc + s._loss_inc)
    assert s.llr == pytest.approx(expected)
    assert s.wins == pytest.approx(0.5)


# --------------------------------------------------------------------------
# value_loss
# --------------------------------------------------------------------------
def _make_position(phase="early"):
    return {
        "position_hash": "h1",
        "legal_actions": [
            {"action_id": "a0", "value": 1.0, "label": "best"},
            {"action_id": "a1", "value": 0.4, "label": "mid"},
            {"action_id": "a2", "value": 0.0, "label": "worst"},
        ],
        "best_action_id": "a0",
        "best_value": 1.0,
        "value_spread": 1.0,
        "phase": phase,
    }


def test_value_loss_best_is_zero():
    pos = _make_position()
    assert value_loss("a0", pos) == 0.0


def test_value_loss_worse_is_positive():
    pos = _make_position()
    assert value_loss("a1", pos) == pytest.approx(0.6)
    assert value_loss("a2", pos) == pytest.approx(1.0)


def test_value_loss_unknown_action_is_spread():
    pos = _make_position()
    assert value_loss("nonexistent", pos) == pytest.approx(pos["value_spread"])


def test_value_loss_nonnegative():
    pos = _make_position()
    for action in pos["legal_actions"]:
        assert value_loss(action["action_id"], pos) >= 0.0


class _StubAgent:
    """Agent that always picks the action with a given id (or first)."""

    def __init__(self, pick_id):
        self.pick_id = pick_id

    def act(self, state, legal_actions):
        for a in legal_actions:
            if a["action_id"] == self.pick_id:
                return a
        return legal_actions[0]


def _decode(position):
    # state is unused by the stub; legal actions are the action dicts.
    return None, list(position["legal_actions"])


def _action_id_fn(action, position):
    return action["action_id"]


def test_suite_value_loss_perfect_agent():
    suite = [_make_position("early"), _make_position("late")]
    agent = _StubAgent("a0")
    out = suite_value_loss(agent, suite, _decode, _action_id_fn)
    assert out["n"] == 2
    assert out["mean_value_loss"] == pytest.approx(0.0)
    assert out["top_move_accuracy"] == pytest.approx(1.0)
    assert set(out["per_phase"]) == {"early", "late"}
    assert out["per_phase"]["early"]["n"] == 1
    assert out["per_phase"]["early"]["top_move_accuracy"] == pytest.approx(1.0)


def test_suite_value_loss_worse_agent_and_per_phase():
    suite = [_make_position("early"), _make_position("late")]
    agent = _StubAgent("a1")  # always the 0.6-loss action
    out = suite_value_loss(agent, suite, _decode, _action_id_fn)
    assert out["mean_value_loss"] == pytest.approx(0.6)
    assert out["top_move_accuracy"] == pytest.approx(0.0)
    assert out["per_phase"]["late"]["mean_value_loss"] == pytest.approx(0.6)
    assert out["per_phase"]["late"]["top_move_accuracy"] == pytest.approx(0.0)


def test_suite_value_loss_mixed_accuracy():
    suite = [_make_position("early"), _make_position("early")]
    # An agent that picks best on the first, worse on the second.
    class Mixed:
        def __init__(self):
            self.calls = 0

        def act(self, state, legal_actions):
            pick = "a0" if self.calls == 0 else "a2"
            self.calls += 1
            for a in legal_actions:
                if a["action_id"] == pick:
                    return a
            return legal_actions[0]

    out = suite_value_loss(Mixed(), suite, _decode, _action_id_fn)
    assert out["top_move_accuracy"] == pytest.approx(0.5)
    assert out["mean_value_loss"] == pytest.approx(0.5)  # (0 + 1)/2
    assert out["per_phase"]["early"]["n"] == 2


def test_top_move_agreement():
    a = {"x": 1.0, "y": 0.5, "z": 0.2}
    b = {"x": 0.9, "y": 0.1, "z": 0.8}
    assert top_move_agreement(a, b) is True
    c = {"x": 0.1, "y": 0.9, "z": 0.2}
    assert top_move_agreement(a, c) is False
    # Both empty -> trivially agree; one empty -> disagree.
    assert top_move_agreement({}, {}) is True
    assert top_move_agreement(a, {}) is False
