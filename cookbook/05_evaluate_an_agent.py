"""Recipe 05 — Evaluate an agent.

Win rate answers "is A better than B?" but not "how good is a single decision?"
This recipe builds the two complementary measurements the arena uses:

  A) VALUE-LOSS on a position suite (per-decision quality).
     We take a set of real positions, compute a deep-MCTS *reference value* for
     every legal move, and score an agent by how much reference value its choice
     gave up (0 = it picked a best move). This costs a few hundred DECISIONS
     instead of hundreds of games, which is what makes prompt/harness sweeps
     (recipe 06) affordable. Top-move accuracy comes along for free.

  B) A RATINGS LADDER (whole-agent strength).
     A round-robin with paired mirrored seeds produces anchored Glicko-2 ratings,
     so several agents land on one comparable scale in a single run.

For a Claude agent you'd also watch its ILLEGAL-MOVE RATE (recipe 04's metadata)
— but a well-formed index agent's illegal rate is 0 by construction, which is the
whole point of the output contract.

This recipe builds a TINY suite (low MCTS budget) so it runs in well under a
minute. Real suites use `python -m arena.cli build-suite --sims 1600`.

Run:  PYTHONPATH=. python cookbook/05_evaluate_an_agent.py
"""
from __future__ import annotations

import contextlib
import io

from arena.agents.greedy import GreedyAgent
from arena.agents.heuristic import HeuristicAgent
from arena.agents.random_agent import RandomAgent
from arena.eval.suite import build_suite
from arena.runner.positions import evaluate_agent_on_suite
from arena.runner.tournament import round_robin


def build_tiny_suite() -> list:
    """Sample a few positions and attach cheap reference values."""
    print("A) value-loss on a position suite")
    print("   building a tiny suite (low MCTS budget)...")
    suite = build_suite(n_games=2, simulations=16, ref_seeds=[1], base_seed=0)
    positions = suite["train"] + suite["dev"] + suite["test"]
    m = suite["meta"]
    print(f"   scored {m['n_scored']} positions "
          f"(mean top-move seed-stability {m['mean_top_move_stability']:.2f})")
    return positions


def score_agents(positions: list) -> None:
    for agent in (RandomAgent(seed=0), GreedyAgent(seed=0), HeuristicAgent(seed=0)):
        # Agents apply moves internally; swallow the engine's scoring chatter.
        with contextlib.redirect_stdout(io.StringIO()):
            res = evaluate_agent_on_suite(agent, positions)
        print(f"   {agent.name:10s}  mean_value_loss={res['mean_value_loss']:.3f}  "
              f"top_move_acc={res['top_move_accuracy']:.2f}  (n={res['n']})")
    print("   lower value-loss = better decisions. This is how you'd rank")
    print("   Claude harness variants without playing full games.")


def rating_ladder() -> None:
    print("\nB) a ratings ladder (Glicko-2, paired mirrored seeds)")
    agents = [RandomAgent(seed=0), GreedyAgent(seed=0), HeuristicAgent(seed=0)]
    # No anchor: all three float, so the ordering reflects the head-to-head
    # results directly. Anchoring a fixed reference agent (see the CLI's
    # --anchor) keeps ratings on one scale ACROSS separate runs, but only makes
    # sense when the anchor isn't itself lopsidedly beaten by the field.
    res = round_robin(agents, seeds=list(range(30)), anchor=None)
    print("   name         rating    +/-2rd")
    for name, rating, rd in res["leaderboard"]:
        print(f"   {name:10s}  {rating:7.1f}   +/- {2 * rd:4.0f}")
    print("   Corroborates recipe 02's win rates and section A's value-loss:")
    print("   heuristic > greedy > random.")


if __name__ == "__main__":
    positions = build_tiny_suite()
    score_agents(positions)
    rating_ladder()
