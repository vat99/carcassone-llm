"""Tests for the arena baseline agents (RandomAgent, GreedyAgent,
HeuristicAgent, MCTSAgent).

The engine prints scoring debug lines to stdout, so anything that applies
actions or plays games is wrapped in ``redirect_stdout`` to keep test output
quiet, per the arena convention.
"""
from __future__ import annotations

import contextlib
import io

import pytest

from arena.core import engine
from arena.core.encoding import action_id
from arena.agents.random_agent import RandomAgent
from arena.agents.greedy import GreedyAgent
from arena.agents.heuristic import HeuristicAgent
from arena.agents.mcts import MCTSAgent


@contextlib.contextmanager
def _quiet():
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def _play_full_game(agents, seed):
    """Play a complete game between two agents; return the terminal state."""
    with _quiet():
        state = engine.new_game(seed=seed, players=2)
        for a in agents:
            a.reset()
        guard = 0
        while not engine.is_terminal(state):
            guard += 1
            assert guard < 100000, "game did not terminate"
            legal = engine.legal_actions(state)
            assert legal, "non-terminal state with no legal actions"
            player = engine.current_player(state)
            action = agents[player].act(state, legal)
            assert action in legal, "agent returned an illegal action"
            state = engine.apply_action(state, action)
    return state


def _sample_state(seed, steps):
    """Advance a random game a few plies to reach a mid-game state."""
    with _quiet():
        rng_agent = RandomAgent(seed=seed)
        state = engine.new_game(seed=seed, players=2)
        for _ in range(steps):
            if engine.is_terminal(state):
                break
            legal = engine.legal_actions(state)
            action = rng_agent.act(state, legal)
            state = engine.apply_action(state, action)
    return state


def _make_agent(kind):
    if kind == "random":
        return RandomAgent(seed=1), RandomAgent(seed=2)
    if kind == "greedy":
        return GreedyAgent(seed=1), GreedyAgent(seed=2)
    if kind == "heuristic":
        return HeuristicAgent(seed=1), HeuristicAgent(seed=2)
    if kind == "mcts":
        return MCTSAgent(simulations=20, seed=1), MCTSAgent(simulations=20, seed=2)
    raise ValueError(kind)


# --- full game to termination -----------------------------------------------
@pytest.mark.parametrize("kind", ["random", "greedy", "heuristic"])
def test_agent_plays_full_game(kind):
    agents = _make_agent(kind)
    state = _play_full_game(agents, seed=7)
    assert engine.is_terminal(state)
    res = engine.result(state)
    assert sorted(res) in ([0.0, 1.0], [0.5, 0.5])


def test_mcts_plays_full_game():
    # Small sims, single game, kept fast.
    agents = (MCTSAgent(simulations=8, seed=1), RandomAgent(seed=3))
    state = _play_full_game(agents, seed=11)
    assert engine.is_terminal(state)


# --- returned action is always legal ----------------------------------------
@pytest.mark.parametrize("kind", ["random", "greedy", "heuristic", "mcts"])
def test_returned_action_is_legal(kind):
    agent = _make_agent(kind)[0]
    agent.reset()
    state = _sample_state(seed=5, steps=6)
    if engine.is_terminal(state):
        pytest.skip("sampled state already terminal")
    with _quiet():
        legal = engine.legal_actions(state)
        action = agent.act(state, legal)
    assert action in legal


# --- greedy maximizes immediate delta ---------------------------------------
def test_greedy_picks_max_delta():
    agent = GreedyAgent(seed=1)
    agent.reset()
    state = _sample_state(seed=9, steps=8)
    if engine.is_terminal(state):
        pytest.skip("sampled state already terminal")
    with _quiet():
        legal = engine.legal_actions(state)
        player = engine.current_player(state)
        base = engine.scores(state)
        deltas = {
            action_id(a): engine.scores(engine.apply_action(state, a))[player] - base[player]
            for a in legal
        }
        chosen = agent.act(state, legal)
    chosen_delta = deltas[action_id(chosen)]
    assert chosen_delta == max(deltas.values())


# --- mcts evaluate contract -------------------------------------------------
def test_mcts_evaluate_contract():
    agent = MCTSAgent(simulations=30, seed=4)
    agent.reset()
    state = _sample_state(seed=13, steps=6)
    if engine.is_terminal(state):
        pytest.skip("sampled state already terminal")
    with _quiet():
        legal = engine.legal_actions(state)
        report = agent.evaluate(state, legal)
        action = agent.act(state, legal)

    assert set(report.keys()) == {"values", "visits", "best_action_id", "value_spread"}
    assert set(report["visits"].keys()) == {action_id(a) for a in legal}
    assert set(report["values"].keys()) == {action_id(a) for a in legal}
    assert sum(report["visits"].values()) <= agent.simulations
    assert report["best_action_id"] in report["visits"]
    assert report["value_spread"] >= 0.0
    assert action in legal
    assert 0.0 <= min(report["values"].values())
    assert max(report["values"].values()) <= 1.0
    assert agent.last_meta == {"simulations": 30, "root_legal": len(legal)}


# --- determinism when seeded ------------------------------------------------
def test_random_agent_deterministic():
    state = _sample_state(seed=21, steps=5)
    if engine.is_terminal(state):
        pytest.skip("sampled state already terminal")
    with _quiet():
        legal = engine.legal_actions(state)
        a1 = RandomAgent(seed=99)
        a1.reset()
        first = a1.act(state, legal)
        a2 = RandomAgent(seed=99)
        a2.reset()
        second = a2.act(state, legal)
    assert action_id(first) == action_id(second)


def test_mcts_returns_legal_small_sims():
    agent = MCTSAgent(simulations=30, seed=2)
    agent.reset()
    state = _sample_state(seed=17, steps=4)
    if engine.is_terminal(state):
        pytest.skip("sampled state already terminal")
    with _quiet():
        legal = engine.legal_actions(state)
        action = agent.act(state, legal)
    assert action in legal
