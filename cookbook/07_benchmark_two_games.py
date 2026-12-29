"""Recipe 07: benchmark a model on Carcassonne and Faraway

The earlier recipes build one Carcassonne agent. This one runs the finished
benchmark, `arena.bench`, which asks the same question in two games:

* **Carcassonne**: plan on a shared, open board.
* **Faraway**: choose in secret, and plan backwards, because the last region
  played is scored first.

A model sees only text and answers `MOVE: <number>`. Here a scripted client
plays the part of the model, so nothing is spent. To test Claude, replace
`ScriptedClient(...)` with `AnthropicClient("claude-opus-5-6", effort="medium")`.
"""
import re

from arena.agents.llm import ScriptedClient
from arena.bench import run
from arena.bench.llm import BenchLLM
from arena.store.cost import CostTracker


def last_option(prompt: str) -> str:
    """A stand-in for a model: always picks the last option on the list."""
    return "I will take the last one.\nMOVE: " + re.findall(r"^(\d+): ", prompt, re.M)[-1]


def main() -> None:
    client = ScriptedClient(last_option)

    print("1) what the model is asked in Faraway\n")
    game = run.GAMES["faraway"]
    s = game.new(seed=3)
    print(game.prompt(game.observe(s, 0), game.legal(s))[0])

    print("\n2) three decks per game, each played from both seats")
    for name, opponent in (("carcassonne", "heuristic"), ("faraway", "greedy")):
        rows, decisions, _ = run.match_llm(name, client, [opponent], seeds=[0, 1, 2],
                                           cost=CostTracker(budget_usd=1.0, prices={"scripted": {"input": 0, "output": 0}}))
        m = run.summarize(rows)[opponent]
        print(f"   {name:12} vs {opponent:10} win rate {m['win_rate']:.0%}, margin {m['margin']:+.1f}, "
              f"{run.decision_stats(decisions)['decisions']} decisions")

    print("\n3) single Faraway decisions, scored in fame lost against a deep search")
    suite = run.load_suite()
    result = run.run_suite(lambda i: BenchLLM(game, client), suite)
    print(f"   scripted model: {result['fame_lost_per_decision']} fame lost per decision")
    result = run.run_suite(lambda i: game.make_agent("mc50", seed=i), suite)
    print(f"   mc50:           {result['fame_lost_per_decision']} fame lost per decision")


if __name__ == "__main__":
    main()
