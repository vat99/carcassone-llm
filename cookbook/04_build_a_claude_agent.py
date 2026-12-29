"""Recipe 04 — Build a Claude agent (the centerpiece).

An LLM policy that can actually finish a game needs four things beyond "call the
model":

  1. A strict OUTPUT CONTRACT (recipe 03): reply with a candidate index.
  2. VALIDATION + REPAIR: an unparseable or out-of-range reply is fed back with
     the specific violation, up to `max_retries` times.
  3. A DETERMINISTIC FALLBACK: if repair is exhausted, a greedy agent picks, so
     the agent ALWAYS returns a legal move and never stalls a game.
  4. MONEY + SPEED CONTROLS: a response cache (re-grading a position is free) and
     a CostTracker with a hard budget guard.

`LLMAgent` wires all four together. Its `client` is the only thing that talks to
a model, so we can drive the entire agent OFFLINE with a `ScriptedClient` — which
is exactly how its behavior is tested and how this recipe stays runnable with no
API key. The final section shows the one-line swap to the real Anthropic client.

Run:  PYTHONPATH=. python cookbook/04_build_a_claude_agent.py
"""
from __future__ import annotations

import re
import tempfile

from arena.agents.greedy import GreedyAgent
from arena.agents.llm import LLMAgent, ScriptedClient
from arena.obs.configs import PRESETS
from arena.runner.game import play_game
from arena.store.cache import ResponseCache
from arena.store.cost import BudgetExceeded, CostTracker

MODEL = "cheap-model"  # priced in arena.store.cost.PRICES


def smart_reply(prompt: str) -> str:
    """A stand-in 'policy': pick the candidate with the best annotated score_delta.

    Parses the `(score_delta=+N)` annotations the baseline_v0 prompt attaches to
    each candidate and returns the index of the max. This lets us exercise the
    full agent — contract, caching, cost — with deterministic, offline behavior
    that actually plays reasonable moves.
    """
    hits = re.findall(r"\[(\d+)\][^\n]*score_delta=([+-]?\d+)", prompt)
    if not hits:
        return "0"
    best_idx, _ = max(hits, key=lambda kv: int(kv[1]))
    return str(best_idx)


def demo_repair_loop() -> None:
    """Show validation + repair + fallback with scripted bad replies."""
    print("1) validation, repair, and fallback")

    # A responder that misbehaves for its first two calls, then complies.
    state = {"n": 0}

    def flaky(prompt: str) -> str:
        state["n"] += 1
        if state["n"] == 1:
            return "hmm, let me think about this"   # malformed: no integer
        if state["n"] == 2:
            return "9999"                            # out of range
        return smart_reply(prompt)                   # finally valid

    from arena.core import engine
    from arena.obs.builder import build_observation  # noqa: F401 (doc reference)

    game_state = engine.new_game(seed=5)
    for _ in range(4):
        game_state = engine.apply_action(game_state, engine.legal_actions(game_state)[0])
    legal = engine.legal_actions(game_state)

    agent = LLMAgent(ScriptedClient(flaky, model=MODEL), config=PRESETS["baseline_v0"],
                     max_retries=2)
    action = agent.act(game_state, legal)
    meta = agent.meta()
    print(f"   returned a legal move after {meta['retries']} repair attempt(s): "
          f"{action is not None}")
    print(f"   fell back to greedy: {meta['fallback_used']}  "
          f"(illegal_cause seen during repair is logged per-attempt)")

    # Now force fallback: a client that never produces a valid index.
    broken = LLMAgent(ScriptedClient(lambda p: "no.", model=MODEL), max_retries=1)
    broken.act(game_state, legal)
    bm = broken.meta()
    print(f"   with an always-malformed client: fallback_used={bm['fallback_used']}, "
          f"illegal_cause={bm['illegal_cause']}")


def demo_full_game() -> None:
    """Play a full LLM(scripted) vs greedy game with cost + cache instrumentation."""
    print("\n2) a full game, instrumented")

    with tempfile.TemporaryDirectory() as tmp:
        cache = ResponseCache(f"{tmp}/cache.sqlite")  # persistent sqlite-backed
        cost = CostTracker(budget_usd=1.00)           # generous; report actual spend
        llm = LLMAgent(ScriptedClient(smart_reply, model=MODEL),
                       config=PRESETS["baseline_v0"], cache=cache, cost=cost,
                       name="llm_scripted")
        greedy = GreedyAgent(seed=0)

        out = play_game([llm, greedy], seed=11)
        print(f"   result: llm={out['result'][0]}, greedy={out['result'][1]}  "
              f"scores={out['scores']}  plies={out['plies']}")
        s = cost.summary()
        print(f"   tokens: in={s['total_input_tokens']}, out={s['total_output_tokens']}")
        print(f"   spend: ${s['total_usd']:.4f} of ${s['budget_usd']:.2f} budget "
              f"(remaining ${s['remaining']:.4f})")
        print(f"   cache: {cache.hits} hits / {cache.misses} misses "
              f"(repeated positions cost nothing)")


def demo_budget_guard() -> None:
    """The cost tracker refuses to spend past its hard budget."""
    print("\n3) the hard budget guard")
    cost = CostTracker(budget_usd=0.001)
    try:
        # Each add() is check-before-commit; a call that would exceed raises.
        for _ in range(10_000):
            cost.add(MODEL, input_tokens=1000, output_tokens=200)
    except BudgetExceeded as exc:
        print(f"   stopped at ${cost.total_usd:.4f}: {type(exc).__name__} "
              f"(nothing recorded for the over-budget call)")


def show_live_wiring() -> None:
    """The only change to go live: swap the client. Everything else is identical."""
    print("\n4) going live with Claude (wiring only — no call made here)")
    print("""   from arena.agents.clients import AnthropicClient
   from arena.agents.llm import LLMAgent
   from arena.store.cost import CostTracker

   client = AnthropicClient(model="claude-opus-5-6")
   agent  = LLMAgent(client,
                     config=PRESETS["baseline_v0"],
                     cost=CostTracker(budget_usd=0.50), # hard spend cap
                     cache=ResponseCache())             # dedup repeated positions
   # agent.act(state, legal)  # -> now calls the real model, still returns a legal move
   Requires:  pip install anthropic   and   ANTHROPIC_API_KEY set.""")


if __name__ == "__main__":
    demo_repair_loop()
    demo_full_game()
    demo_budget_guard()
    show_live_wiring()
