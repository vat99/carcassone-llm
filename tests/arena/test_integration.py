"""Integration tests: game loop, tournament, LLM agent contract, suite (M3/M4/M5)."""
from __future__ import annotations

import re

import pytest

from arena.agents.greedy import GreedyAgent
from arena.agents.heuristic import HeuristicAgent
from arena.agents.llm import LLMAgent, ScriptedClient
from arena.agents.random_agent import RandomAgent
from arena.core import encoding, engine
from arena.eval import suite as suite_mod
from arena.obs.builder import build_observation
from arena.obs.configs import PRESETS
from arena.runner.ablation import enumerate_configs, marginal_contributions
from arena.runner.game import play_game
from arena.runner.positions import evaluate_agent_on_suite
from arena.runner.tournament import paired_match, paired_match_sprt, round_robin
from arena.store.cost import BudgetExceeded, CostTracker
from arena.store.traces import TraceWriter, read_traces


# --- M3: game loop + tournament --------------------------------------------
def test_play_game_completes_and_traces(tmp_path):
    path = tmp_path / "trace.jsonl"
    with TraceWriter(path) as tw:
        out = play_game([RandomAgent(seed=1), GreedyAgent(seed=2)], seed=7, trace_writer=tw)
    assert abs(sum(out["result"]) - 1.0) < 1e-9 or set(out["result"]) == {0.5}
    records = list(read_traces(path))
    assert len(records) == out["plies"]
    r0 = records[0]
    for key in ("game_id", "seed", "ply", "state_hash", "position_hash",
                "player", "agent", "legal_move_count", "chosen_action_id", "phase"):
        assert key in r0


def test_paired_match_is_mirrored():
    a, b = GreedyAgent(seed=1, name="g"), RandomAgent(seed=2, name="r")
    m = paired_match(a, b, seeds=[1, 2, 3])
    assert m["n_games"] == 6  # 3 seeds x 2 seat orderings
    seats = sorted(g["a_seat"] for g in m["games"])
    assert seats == [0, 0, 0, 1, 1, 1]
    assert 0.0 <= m["a_winrate"] <= 1.0


def test_greedy_beats_random_over_seeds():
    """Greedy should outscore random over paired seeds (sanity of the ladder)."""
    m = paired_match(GreedyAgent(seed=0, name="greedy"),
                     RandomAgent(seed=0, name="random"),
                     seeds=list(range(6)))
    assert m["a_winrate"] > 0.5


def test_round_robin_ratings_anchor_fixed():
    agents = [RandomAgent(seed=0, name="random"),
              GreedyAgent(seed=0, name="greedy"),
              HeuristicAgent(seed=0, name="heuristic")]
    res = round_robin(agents, seeds=[1, 2], anchor="random")
    assert res["ratings"]["random"][0] == 1500.0  # anchor pinned
    names = [row[0] for row in res["leaderboard"]]
    assert set(names) == {"random", "greedy", "heuristic"}


def test_sprt_early_stop_greedy_vs_random():
    res = paired_match_sprt(GreedyAgent(seed=0, name="greedy"),
                            RandomAgent(seed=0, name="random"),
                            seeds=list(range(40)))
    assert res["verdict"] in {"accept_h1", "accept_h0", "continue"}


# --- M5: LLM agent output contract -----------------------------------------
def _good_responder(prompt: str) -> str:
    # Reply with the first candidate index that appears in the enumerated list.
    m = re.search(r"^\s*\[?(\d+)\]?[:.) ]", prompt, re.MULTILINE)
    return str(0 if m is None else int(m.group(1)))


def test_llm_agent_valid_choice():
    client = ScriptedClient(_good_responder)
    agent = LLMAgent(client, config=PRESETS["baseline_v0"])
    state = engine.new_game(seed=3)
    # advance a few plies to a richer state
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(6):
            legal = engine.legal_actions(state)
            state = engine.apply_action(state, legal[0])
    legal = engine.legal_actions(state)
    action = agent.act(state, legal)
    assert encoding.action_id(action) in {encoding.action_id(a) for a in legal}
    assert agent.last_meta["fallback_used"] is False


def test_llm_agent_malformed_then_fallback():
    client = ScriptedClient(lambda p: "I don't know, maybe the good one?")
    agent = LLMAgent(client, config=PRESETS["baseline_v0"], max_retries=2)
    state = engine.new_game(seed=5)
    legal = engine.legal_actions(state)
    action = agent.act(state, legal)
    assert action in legal
    assert agent.last_meta["fallback_used"] is True
    assert agent.last_meta["illegal_cause"] == "malformed_output"
    assert agent.last_meta["retries"] == 2  # exhausted retries


def test_llm_agent_out_of_range_cause():
    client = ScriptedClient(lambda p: "9999")
    agent = LLMAgent(client, config=PRESETS["baseline_v0"], max_retries=1)
    state = engine.new_game(seed=5)
    legal = engine.legal_actions(state)
    action = agent.act(state, legal)
    legal_ids = {encoding.action_id(a) for a in legal}
    assert encoding.action_id(action) in legal_ids
    assert agent.last_meta["illegal_cause"] == "nonexistent_index"


def test_llm_cost_budget_guard():
    client = ScriptedClient(lambda p: "0", input_tokens=1000, output_tokens=1000)
    cost = CostTracker(budget_usd=0.0, prices={"scripted": {"input": 1.0, "output": 1.0}})
    agent = LLMAgent(client, config=PRESETS["baseline_v0"], cost=cost)
    state = engine.new_game(seed=1)
    with pytest.raises(BudgetExceeded):
        agent.act(state, engine.legal_actions(state))


def test_llm_cache_avoids_second_call(tmp_path):
    from arena.store.cache import ResponseCache

    calls = {"n": 0}

    def responder(p):
        calls["n"] += 1
        return "0"

    client = ScriptedClient(responder)
    cache = ResponseCache(tmp_path / "cache.sqlite")
    agent = LLMAgent(client, config=PRESETS["baseline_v0"], cache=cache)
    state = engine.new_game(seed=2)
    legal = engine.legal_actions(state)
    agent.act(state, legal)
    first = calls["n"]
    agent.act(state, legal)  # identical prompt -> cache hit, no new client call
    assert calls["n"] == first
    cache.close()


# --- M4: suite reconstruct / build ------------------------------------------
def test_reconstruct_is_exact():
    """Replaying (seed, path) reproduces the exact state hash."""
    import contextlib, io

    seed = 11
    state = engine.new_game(seed=seed)
    path = []
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(10):
            legal = engine.legal_actions(state)
            a = legal[0]
            path.append(encoding.action_id(a))
            state = engine.apply_action(state, a)
    target = encoding.state_hash(state)
    rebuilt = suite_mod.reconstruct(seed, path)
    assert encoding.state_hash(rebuilt) == target


def test_build_tiny_suite_and_eval():
    # Tiny + low sim budget so the test is fast; the pipeline is what we check.
    suite = suite_mod.build_suite(n_games=2, simulations=12, ref_seeds=[1, 2], min_spread=0.0)
    positions = suite["train"] + suite["dev"] + suite["test"]
    assert suite["meta"]["n_scored"] >= 1
    for p in positions:
        assert "best_action_id" in p and "value_spread" in p and "phase" in p
        state, legal = suite_mod.decode(p)
        assert len(legal) >= 1
    # An agent can be scored on it.
    res = evaluate_agent_on_suite(GreedyAgent(seed=0), positions)
    assert res["n"] == len(positions)
    assert res["mean_value_loss"] >= 0.0
    assert 0.0 <= res["top_move_accuracy"] <= 1.0


# --- M6: ablation scaffolding ----------------------------------------------
def test_ablation_enumerate_and_marginals():
    configs = enumerate_configs()
    # 3 x 2 x 3 x 2 x 2 x 3 = 216 configs in the full grid.
    assert len(configs) == 216
    ids = {c.config_id for c in configs}
    assert len(ids) == len(configs)  # config_id is unique per config

    # marginal_contributions over a fake rows table.
    rows = [
        {"config": c.to_dict(), "mean_value_loss": float(i % 5), "config_id": c.config_id}
        for i, c in enumerate(configs)
    ]
    marg = marginal_contributions(rows)
    assert set(marg.keys()) == {
        "board_encoding", "deck_knowledge", "move_annotation",
        "candidate_pruning", "turn_decomposition", "reasoning_structure",
    }
