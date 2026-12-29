import json
import random
import re

import pytest

from arena.agents.llm import Completion, LLMClient
from arena.bench import run
from arena.bench.llm import BenchLLM, parse_move
from arena.eval.rating import RatingSystem, fit_elo
from arena.store.cache import ResponseCache
from arena.store.cost import BudgetExceeded, CostTracker

GAMES = list(run.GAMES.values())
PRICE = {"fake": {"input": 0.001, "output": 0.001}}


class Fake(LLMClient):
    model = cache_id = "fake"

    def __init__(self, reply, stop="end_turn"):
        self.reply, self.stop, self.prompts = reply, stop, []

    def complete(self, system, prompt, temperature):
        self.prompts.append(prompt)
        text = self.reply(prompt) if callable(self.reply) else self.reply
        return Completion(text, 100, 10, self.stop)


def _state(game, plies, seed=5):
    s, a = game.new(seed), game.make_agent("heuristic")
    for _ in range(plies):
        s = game.apply(s, a.act(game.observe(s, game.to_act(s)), game.legal(s)))
    while len(game.legal(s)) == 1:
        s = game.apply(s, game.legal(s)[0])
    return s


@pytest.mark.parametrize("text,move", [
    ("MOVE: 4", 4), ("I weighed 2 and 7.\n**MOVE: 3**", 3), ("MOVE: 1\nNo wait.\nMOVE: 2", 2), ("6", 6),
    ("this scores 9 points", None), ("", None), ("MOVE: north", None),
])
def test_parse_move(text, move):
    assert parse_move(text) == move


@pytest.mark.parametrize("game", GAMES, ids=lambda g: g.name)
def test_every_option_in_a_prompt_is_legal(game):
    rng = random.Random(0)
    s = game.new(1)
    while not game.terminal(s):
        legal = game.legal(s)
        text, options = game.prompt(game.observe(s, game.to_act(s)), legal)
        assert options and all(o in legal for o in options)
        assert len(re.findall(r"^\d+: ", text, re.M)) == len(options)
        s = game.apply(s, rng.choice(legal))


def test_carcassonne_prompt_does_not_reveal_the_deck_order():
    game = run.GAMES["carcassonne"]
    s = _state(game, 20)
    before = game.prompt(s, game.legal(s))[0]
    s.deck = s.deck[::-1]
    assert game.prompt(s, game.legal(s))[0] == before


@pytest.mark.parametrize("game", GAMES, ids=lambda g: g.name)
def test_repair_then_success(game):
    s = _state(game, 6)
    replies = iter(["hmm, 9 points", "MOVE: 999", "MOVE: 0"])
    client = Fake(lambda p: next(replies))
    me = BenchLLM(game, client)
    me.reset()
    a = me.act(game.observe(s, game.to_act(s)), game.legal(s))
    assert game.action_id(a) in {game.action_id(x) for x in game.legal(s)}
    assert me.meta()["bad_replies"] == ["malformed", "out_of_range"] and not me.meta()["failed"]
    assert "999 is not one of the options" in client.prompts[2]


@pytest.mark.parametrize("stop,cause", [("refusal", "refusal"), ("max_tokens", "truncated")])
def test_failure_is_counted_with_its_cause(stop, cause):
    game = run.GAMES["faraway"]
    s = _state(game, 0)
    me = BenchLLM(game, Fake("", stop))
    me.reset()
    assert me.act(game.observe(s, 0), game.legal(s)) in game.legal(s)
    assert me.meta()["failed"] and me.meta()["bad_replies"] == [cause] * 3


def test_cache_replays_a_run_for_free(tmp_path):
    client = Fake("MOVE: 0")
    kw = dict(opponents=["random"], seeds=[0, 1], workers=4)
    cache = ResponseCache(tmp_path / "c.sqlite")
    first = run.match_llm("faraway", client, cache=cache, cost=CostTracker(1.0, PRICE), **kw)
    n, cost = len(client.prompts), CostTracker(1.0, PRICE)
    again = run.match_llm("faraway", client, cache=cache, cost=cost, **kw)
    assert first[0] == again[0] and len(client.prompts) == n and cost.total_usd == 0


def test_budget_stops_the_run_and_keeps_whole_pairs(tmp_path):
    # 0.00011 USD per call and about 19 calls per game: money for a few games.
    trace = tmp_path / "t.jsonl"
    rows, _, stopped = run.match_llm("faraway", Fake("MOVE: 0"), ["random"], list(range(20)),
                                     cost=CostTracker(0.012, PRICE), workers=2, trace_path=str(trace))
    assert stopped and 0 < len(rows) < 40
    seats = {}
    for r in rows:
        seats.setdefault(r["seed"], set()).add(r["seat"])
    assert all(v == {0, 1} for v in seats.values())
    assert json.loads(trace.read_text().splitlines()[0])["game"] == "faraway"


@pytest.mark.parametrize("name", list(run.GAMES))
def test_matches_are_reproducible(name):
    a = run.match(name, "heuristic", ["random"], [0, 1], workers=1)
    assert a == run.match(name, "heuristic", ["random"], [0, 1], workers=2)
    assert len(a) == 4


def test_summary_uses_the_players_own_side():
    rows = [{"opponent": "x", "seed": 0, "seat": s, "result": 1.0, "score": 10, "opponent_score": 4} for s in (0, 1)]
    out = run.summarize(rows)["x"]
    assert out["win_rate"] == 1 and out["margin"] == 6 and out["margin_95"] == [6, 6]


def test_suite_positions_rebuild_and_the_best_move_costs_nothing():
    suite = run.load_suite()
    assert len(suite["positions"]) >= 50
    game = run.GAMES["faraway"]
    for p in suite["positions"]:
        s = run.rebuild(p)
        assert s.phase == p["phase"] and {str(a) for a in game.legal(s)} == set(p["values"])

    class Perfect:
        def __init__(self, p):
            self.p = p

        def reset(self):
            pass

        def meta(self):
            return {}

        def act(self, view, legal):
            return max(legal, key=lambda a: self.p["values"][str(a)])

    out = run.run_suite(lambda i: Perfect(suite["positions"][i]), suite)
    assert out["fame_lost_per_decision"] == 0 and out["best_move_rate"] == 1


def test_leaderboard_counts_a_repeated_game_once(tmp_path):
    rows = run.match("faraway", "greedy", ["random", "heuristic"], [0, 1, 2], workers=1)
    for _ in range(2):
        run.save_result(str(tmp_path), {"game": "faraway", "kind": "match", "agent": "greedy", "rows": rows})
    text = run.leaderboard(str(tmp_path))
    assert re.search(r"\| heuristic \| 1000 \| 6 \|", text) and "| greedy vs random | 6 |" in text


def test_anchored_ratings_keep_the_order():
    """Regression: anchoring on the weakest agent used to rank it above a winner."""
    r = RatingSystem(anchor="random")
    for _ in range(20):
        r.add_result("greedy", "random", 1.0)
        r.add_result("best", "greedy", 1.0)
        r.add_result("best", "random", 1.0)
    r.update()
    assert [n for n, _, _ in r.leaderboard()] == ["best", "greedy", "random"]
    assert r.ratings()["random"].rating == pytest.approx(1500)


def test_fit_elo_matches_the_formula():
    games = [("a", "b", 1.0)] * 3 + [("a", "b", 0.0)]
    elo = fit_elo(games, anchor="b", prior_games=0)
    assert elo["b"] == 1000 and elo["a"] == pytest.approx(1000 + 400 * 0.4771, abs=0.5)


def test_budget_error_type():
    with pytest.raises(BudgetExceeded):
        CostTracker(0.0001, PRICE).add("fake", 1000, 0)
