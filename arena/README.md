# Carcassonne AI Arena

> For scores you can compare between models, use the benchmark in
> [`arena/bench`](bench/README.md), which covers Carcassonne and Faraway. This page describes
> the Carcassonne research tools underneath it.

Harness- and prompt-engineering infrastructure for measuring LLM play on
Carcassonne, built as a tested layer on top of the existing `wingedsheep`
engine. The build follows the milestone-gated plan; this package implements the
pure-engineering foundation (M0–M4), the LLM output contract (M5), and the
scaffolding for the ablation and hybrid milestones (M6/M8).

## Why a layer, not a rewrite

The repo already contains a full base-game engine with farm scoring and tests.
Re-implementing a correct Carcassonne engine (especially farms) is exactly the
high-risk work the plan warns about, so the arena wraps the existing engine and
spends its correctness budget on **property tests, invariants, and a brute-force
move-gen oracle** instead. The changes are documented below, and the scoring
bugs fixed in December 2026 are listed in `RULES.md` §8.1.

## Engine changes (upstream, minimal)

| Change | File | Why |
|---|---|---|
| `int(winners[0])` → `.flatten()` | `utils/points_collector.py` | numpy ≥1.22 raises on `int()` of a 1-elem array; scoring crashed on every tie-break |
| Frontier-only move scan + precomputed rotations | `utils/tile_position_finder.py` | full 35×35 scan recomputed rotated tile geometry ~340k×/game |
| `Tile.__deepcopy__` returns self | `objects/tile.py` | tiles are immutable values; sharing them removes the bulk of per-action copy cost |
| Custom `CarcassonneGameState.__deepcopy__` | `carcassonne_game_state.py` | copy only the mutated containers, share immutable leaves |

Net effect: **~7.4 s → ~0.03 s per random game** (≈250×). Move generation is
proven equivalent to the original brute-force scan by a test oracle. 10k random
games run in ~5 min on 4 cores (the plan's M1 throughput gate).

## Layout

```
arena/
  core/       engine.py (functional wrapper), encoding.py (serialize + stable
              state/position hashes + stable action IDs)
  adapters/   base.py (Env interface), local.py (headless simulator)
  obs/        configs.py (HarnessConfig + presets), builder.py (config-driven
              observation / prompt construction) — the M6 axes as data
  agents/     random, greedy, heuristic, planner, mcts (determinized), llm (M5 contract),
              clients.py (optional Anthropic client), base.py
  eval/       rating.py (Glicko-2), sprt.py, value_loss.py, reference.py
              (deep-MCTS reference values), suite.py (position suite)
  runner/     game.py (one game), tournament.py (paired seeds + Glicko-2 + SPRT),
              soak.py (M1 conformance), positions.py (per-decision eval),
              ablation.py (M6 matrix)
  store/      traces.py (JSONL decisions), cache.py (response cache), cost.py
              (token/$ accounting + hard budget guard)
  cli.py      soak / ladder / build-suite / eval-suite
RULES.md      M0 frozen ruleset (base game, 2p, farmers on, no river)
```

## Milestone mapping

| Milestone | Where |
|---|---|
| M0 frozen ruleset | `RULES.md` |
| M1 core + invariants | `arena/core/`, `tests/arena/test_core_invariants.py`, `arena/runner/soak.py` |
| M2 replay conformance | `state_hash` + `RULES.md` divergence table; replay reader is the next adapter |
| M3 baselines + harness | `arena/agents/{random,greedy,heuristic,mcts}.py`, `arena/runner/tournament.py`, `arena/eval/{rating,sprt}.py`, `arena/store/` |
| M4 suite + reference values | `arena/eval/{reference,suite}.py`, `arena/runner/positions.py`, `value_loss` |
| M5 LLM agent + contract | `arena/agents/llm.py`, `arena/store/{cache,cost}.py` |
| M6 ablation matrix | `arena/obs/`, `arena/runner/ablation.py` |
| M8 hybrid (model as prior) | `MCTSAgent` already exposes `evaluate`; a prior hook is the next step |

## Quick start

```bash
pip install numpy pillow          # engine deps (pytest to run tests)
python -m pytest tests -q         # full suite (engine + arena)

python -m arena.cli soak -n 10000 -w 4          # M1 conformance + throughput
python -m arena.cli ladder --agents random greedy heuristic mcts100 --seeds 4
python -m arena.cli build-suite --games 20 --sims 1600 --out suite.json
python -m arena.cli eval-suite --suite suite.json --agent heuristic --split dev
```

## Using the LLM agent

```python
from arena.agents.llm import LLMAgent
from arena.agents.clients import AnthropicClient   # optional; needs `anthropic`
from arena.obs.configs import PRESETS
from arena.store.cache import ResponseCache
from arena.store.cost import CostTracker

agent = LLMAgent(
    client=AnthropicClient(model="claude-opus-5-6"),
    config=PRESETS["rich"],
    cache=ResponseCache("cache.sqlite"),      # re-grading cached positions is free
    cost=CostTracker(budget_usd=40.0),        # hard guard: raises BudgetExceeded
)
```

The agent enumerates legal (optionally pruned) candidates, the model replies with
an index, and an unparseable/out-of-range reply triggers up to 2 repair turns
before a deterministic greedy fallback. Illegal-move rate is recorded per
decision, broken down by cause (`malformed_output` / `nonexistent_index`).

## What is intentionally not done here

Reference-value computation at full budget, the full ablation sweep, and DSPy
prompt optimization (M7) are compute/API jobs, not code — the machinery to run
them is here (`build_suite`, `run_ablation`, `LLMAgent`, cache, cost guard), but
the runs themselves are left to a budgeted session. The BGA replay adapter (M2)
and live adapter (M9) implement the same `Env` interface and are the next
adapters to add.
