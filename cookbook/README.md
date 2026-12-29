# Carcassonne AI Cookbook

A set of self-contained, runnable recipes for building and evaluating an **LLM
agent that plays Carcassonne** — end to end, from wrapping the rules engine to
sweeping Claude prompt variants. In the spirit of the
[Anthropic Cookbook](https://github.com/anthropics/anthropic-cookbook): each
recipe teaches one idea, runs on its own, and is short enough to read in a
sitting.

The recipes import the `arena/` library (the reusable machinery) and narrate it.
They are designed to run **fully offline** — no API key required — by driving the
LLM agent with a deterministic scripted client. Each recipe also shows the
one-line swap to a **live Claude client**.

## The arc

| # | Recipe | What you learn |
|---|--------|----------------|
| 01 | [Engine as a value](01_engine_as_a_value.py) | States are immutable values; everything lives behind a tiny `Env` surface. Play a game, check invariants. |
| 02 | [Baseline agents](02_baseline_agents.py) | Random → greedy → heuristic. Why the meeple economy is the whole game. Measured with paired mirrored seeds. |
| 03 | [Observations & the output contract](03_observations_and_output_contract.py) | Turn a state into a prompt; ask the model for a **candidate index**. The contract that makes illegal moves impossible-by-construction. |
| 04 | [Build a Claude agent](04_build_a_claude_agent.py) | The centerpiece: validation + repair + fallback, response cache, cost tracking with a hard budget guard. Runs offline; swaps to live Claude in one line. |
| 05 | [Evaluate an agent](05_evaluate_an_agent.py) | Per-decision **value-loss** on an MCTS-scored position suite, plus a Glicko-2 ratings ladder. Two complementary measurements. |
| 06 | [Sweep the harness](06_sweep_the_harness.py) | Every prompt choice is a config axis, so prompt engineering becomes a *search*. Enumerate the grid, score each variant, keep the best. |
| 07 | [Benchmark two games](07_benchmark_two_games.py) | The finished benchmark: Carcassonne and Faraway, full games and single decisions. |

Every recipe ships as a runnable **`.py` script** (the source of truth, verified
end-to-end) and a narrative **`.ipynb` notebook** with the same code and its real
output inlined. `python cookbook/build_notebooks.py` rebuilds the notebooks.

## Running

From the repository root:

```bash
pip install -r requirements.txt        # engine + numpy
PYTHONPATH=. python cookbook/01_engine_as_a_value.py
PYTHONPATH=. python cookbook/02_baseline_agents.py
# ... etc.
```

Recipes 05 and 06 build a *tiny* MCTS-scored position suite so they finish in
well under a minute. For real suites and ladders, use the CLI:

```bash
PYTHONPATH=. python -m arena.cli soak        -n 10000 -w 4          # conformance
PYTHONPATH=. python -m arena.cli ladder      --seeds 20            # rating ladder
PYTHONPATH=. python -m arena.cli build-suite --sims 1600 --out suite.json
PYTHONPATH=. python -m arena.cli eval-suite  --suite suite.json --agent greedy
```

## Going live with Claude

The LLM agent talks to a model only through its `client`. Offline, that's a
`ScriptedClient`; live, it's `AnthropicClient`:

```python
from arena.agents.clients import AnthropicClient
from arena.agents.llm import LLMAgent
from arena.obs.configs import PRESETS
from arena.store.cost import CostTracker

agent = LLMAgent(
    AnthropicClient(model="claude-opus-5-6"),
    config=PRESETS["baseline_v0"],
    cost=CostTracker(budget_usd=0.50),   # hard spend cap
)
```

Requires `pip install anthropic` and a sign-in:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

## What's under `arena/`

- `core/` — immutable engine wrapper, canonical serialization, stable hashes/ids.
- `adapters/` — the `Env` interface + the headless local simulator.
- `agents/` — random, greedy, heuristic, MCTS, and the LLM agent.
- `obs/` — config-driven observation builder (the 6 prompt axes).
- `eval/` — MCTS reference values, position suites, value-loss, Glicko-2, SPRT.
- `runner/` — play a game, tournaments, soak tests, position sampling, ablations.
- `store/` — response cache, cost tracker, JSONL traces.

The frozen ruleset the whole arena plays is in [`../RULES.md`](../RULES.md).
