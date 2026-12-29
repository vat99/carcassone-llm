"""Recipe 02 — Baseline agents you can beat.

Before spending a single token on an LLM, you want cheap opponents that (a) give
the LLM something to be measured against and (b) establish that "smarter" agents
actually win more games in this harness. We build three, each a strict
improvement on the last:

  * RandomAgent    — uniform legal move. The control.
  * GreedyAgent    — one-ply lookahead; play the move with the best immediate
                     score delta. Myopic but not stupid.
  * HeuristicAgent — greedy PLUS a meeple-economy term. This is the subtle one:
                     a feature only scores when it CLOSES, so a meeple placement
                     usually has score delta 0. Pure greedy therefore places
                     meeples ~randomly. Giving an explicit "claim value" to
                     occupying a fresh feature is what turns greedy into a real
                     opponent.

Every agent implements the same 3-line contract (`act(state, legal) -> action`),
so they are interchangeable everywhere in the arena.

Run:  PYTHONPATH=. python cookbook/02_baseline_agents.py
"""
from __future__ import annotations

from arena.agents.greedy import GreedyAgent
from arena.agents.heuristic import HeuristicAgent
from arena.agents.random_agent import RandomAgent
from arena.runner.tournament import paired_match


def head_to_head(agent_a, agent_b, seeds) -> None:
    """Paired mirrored seeds: each seed played twice with seats swapped.

    That single trick cancels most of the deck luck out of the comparison — both
    agents face the same two decks from both sides — so a small number of seeds
    already separates agents of clearly different strength.
    """
    m = paired_match(agent_a, agent_b, seeds=seeds)
    print(f"  {agent_a.name:10s} vs {agent_b.name:10s}: "
          f"{agent_a.name} win rate = {m['a_winrate']:.2f} "
          f"over {m['n_games']} games")


if __name__ == "__main__":
    seeds = list(range(15))  # 15 seeds -> 30 games per matchup (mirrored)

    print("baseline ladder (paired mirrored seeds)")
    head_to_head(GreedyAgent(seed=0), RandomAgent(seed=0), seeds)
    head_to_head(HeuristicAgent(seed=0), RandomAgent(seed=0), seeds)
    head_to_head(HeuristicAgent(seed=0), GreedyAgent(seed=0), seeds)

    print("\nExpected ordering: heuristic > greedy > random.")
    print("The heuristic's entire edge over greedy is the meeple-economy term —")
    print("claiming features instead of placing meeples at random.")
