"""Tournament harness with paired mirrored seeds, Glicko-2, and SPRT (M3).

The single most important variance-reduction trick here is **paired mirrored
seeds**: every seed is played twice with the seats swapped, so both agents face
the same two decks from both sides. A pairing therefore contributes two results
that cancel most of the deck-luck out of the comparison.
"""
from __future__ import annotations

import itertools
from typing import Dict, List, Optional, Sequence

from arena.adapters.local import LocalEnv
from arena.eval.rating import RatingSystem
from arena.eval.sprt import SPRT
from arena.runner.game import play_game
from arena.store.traces import TraceWriter


def paired_match(
    agent_a,
    agent_b,
    seeds: Sequence[int],
    trace_writer: Optional[TraceWriter] = None,
) -> Dict:
    """Play ``agent_a`` vs ``agent_b`` over ``seeds``, each seed twice with seats
    swapped. Returns aggregate results from agent_a's perspective.

    Yields, per seed, two games: (a as P0, b as P1) and (b as P0, a as P1).
    """
    a_score = 0.0
    games = []
    for seed in seeds:
        # Game 1: a is player 0, b is player 1.
        g1 = play_game([agent_a, agent_b], seed=seed, env=LocalEnv(players=2),
                       trace_writer=trace_writer, game_id=f"s{seed}_ab")
        a_score += g1["result"][0]
        games.append({"seed": seed, "a_seat": 0, "result_a": g1["result"][0],
                      "scores": g1["scores"]})

        # Game 2: seats swapped — b is player 0, a is player 1.
        g2 = play_game([agent_b, agent_a], seed=seed, env=LocalEnv(players=2),
                       trace_writer=trace_writer, game_id=f"s{seed}_ba")
        a_score += g2["result"][1]
        games.append({"seed": seed, "a_seat": 1, "result_a": g2["result"][1],
                      "scores": g2["scores"]})

    n = 2 * len(seeds)
    return {
        "agent_a": agent_a.name,
        "agent_b": agent_b.name,
        "n_games": n,
        "a_score": a_score,
        "a_winrate": a_score / n if n else 0.0,
        "games": games,
    }


def paired_match_sprt(
    agent_a,
    agent_b,
    seeds: Sequence[int],
    sprt: Optional[SPRT] = None,
    trace_writer: Optional[TraceWriter] = None,
) -> Dict:
    """Like ``paired_match`` but stops early once an SPRT verdict is reached.

    Seeds are consumed in order; both mirrored games of a seed are always played
    (kept as a pair) before checking the SPRT verdict.
    """
    if sprt is None:
        sprt = SPRT()
    a_score = 0.0
    played = 0
    verdict = "continue"
    for seed in seeds:
        g1 = play_game([agent_a, agent_b], seed=seed, env=LocalEnv(players=2),
                       trace_writer=trace_writer, game_id=f"s{seed}_ab")
        g2 = play_game([agent_b, agent_a], seed=seed, env=LocalEnv(players=2),
                       trace_writer=trace_writer, game_id=f"s{seed}_ba")
        for score in (g1["result"][0], g2["result"][1]):
            a_score += score
            played += 1
            verdict = sprt.update(score)
        if verdict != "continue":
            break
    return {
        "agent_a": agent_a.name,
        "agent_b": agent_b.name,
        "n_games": played,
        "a_score": a_score,
        "a_winrate": a_score / played if played else 0.0,
        "verdict": verdict,
        "llr": sprt.llr,
    }


def round_robin(
    agents: List,
    seeds: Sequence[int],
    anchor: Optional[str] = None,
    trace_writer: Optional[TraceWriter] = None,
) -> Dict:
    """Full round-robin with paired mirrored seeds, producing Glicko-2 ratings.

    ``anchor`` pins one agent's rating fixed so ratings stay comparable across
    runs (the plan's "anchored reference agent").
    """
    rating = RatingSystem(anchor=anchor)
    pair_results = []
    for a, b in itertools.combinations(agents, 2):
        m = paired_match(a, b, seeds, trace_writer=trace_writer)
        pair_results.append(m)
        for g in m["games"]:
            # result_a is from a's perspective; record both orientations.
            rating.add_result(a.name, b.name, g["result_a"])
    rating.update()
    return {
        "leaderboard": rating.leaderboard(),
        "ratings": {k: (v.rating, v.rd) for k, v in rating.ratings().items()},
        "pairwise": pair_results,
    }
