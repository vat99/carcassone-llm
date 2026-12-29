"""Recipe 06 — Sweep the harness.

Recipe 03 made every prompt/observation choice an axis of a `HarnessConfig`, so a
"variant" is data, not code. That is what makes prompt engineering here a *search*
instead of guesswork: enumerate the axis grid, score each variant, keep the best.

This recipe shows both halves:

  1. The grid is real and each axis genuinely changes what Claude sees. We hold
     everything at a baseline and flip one axis at a time, measuring the prompt
     the model would receive (characters, candidate count, whether score signals
     are shown). These numbers are deterministic — no model call needed.

  2. To RANK variants you score each on the value-loss suite from recipe 05:
     `run_ablation(agent_factory, positions)` evaluates every config and
     `marginal_contributions(rows)` reports what each axis level costs. That step
     needs a client that actually reads the prompt wording — i.e. a live Claude
     client (recipe 04) — so we show the exact call rather than fake offline
     numbers with a stand-in that ignores wording.

Run:  PYTHONPATH=. python cookbook/06_sweep_the_harness.py
"""
from __future__ import annotations

from arena.core import engine
from arena.obs.builder import build_observation
from arena.obs.configs import (
    BoardEncoding,
    CandidatePruning,
    DeckKnowledge,
    HarnessConfig,
    MoveAnnotation,
    ReasoningStructure,
)
from arena.runner.ablation import enumerate_configs


def midgame_position():
    """A non-trivial position with meeple choices available."""
    state = engine.new_game(seed=3)
    for _ in range(20):
        state = engine.apply_action(state, engine.legal_actions(state)[0])
    return state, engine.legal_actions(state)


def probe(config: HarnessConfig, state, legal) -> dict:
    obs = build_observation(state, legal, config)
    text = obs["text"]
    return {
        "prompt_chars": len(text),
        "n_candidates": len(obs["candidates"]),
        "shows_delta": "score_delta=" in text,
        "shows_deck": "remaining" in text.lower(),
    }


if __name__ == "__main__":
    print(f"the full axis grid enumerates {len(enumerate_configs())} configs "
          "(cross product of 6 axes).")
    sample_ids = [c.config_id for c in enumerate_configs()[:3]]
    print(f"example config_ids: {sample_ids}\n")

    state, legal = midgame_position()
    print(f"probing one fixed position ({len(legal)} legal moves), "
          "flipping ONE axis at a time from baseline:\n")

    baseline = HarnessConfig()  # library defaults
    variants = {
        "baseline": baseline,
        "board=ascii_grid": HarnessConfig(board_encoding=BoardEncoding.ASCII_GRID),
        "board=feature": HarnessConfig(board_encoding=BoardEncoding.FEATURE_CENTRIC),
        "annotation=none": HarnessConfig(move_annotation=MoveAnnotation.NONE),
        "annotation=full": HarnessConfig(move_annotation=MoveAnnotation.FULL),
        "deck=counts": HarnessConfig(deck_knowledge=DeckKnowledge.REMAINING_COUNTS),
        "pruning=top_k(8)": HarnessConfig(candidate_pruning=CandidatePruning.TOP_K, top_k=8),
        "reasoning=cot": HarnessConfig(reasoning_structure=ReasoningStructure.COT),
    }

    print(f"  {'variant':20s} {'chars':>6} {'cands':>6} {'delta':>6} {'deck':>6}")
    for label, cfg in variants.items():
        p = probe(cfg, state, legal)
        print(f"  {label:20s} {p['prompt_chars']:>6} {p['n_candidates']:>6} "
              f"{str(p['shows_delta']):>6} {str(p['shows_deck']):>6}")

    print("\nEach axis measurably changes the prompt: pruning cuts the candidate")
    print("count, deck knowledge and annotation add signal (and tokens), board")
    print("encoding reshapes the whole view. That is the search space.\n")

    print("To RANK these variants by decision quality, score each on the suite")
    print("(recipe 05) with a live Claude client:\n")
    print("""    from arena.agents.clients import AnthropicClient
    from arena.agents.llm import LLMAgent
    from arena.runner.ablation import run_ablation, marginal_contributions, enumerate_configs

    def factory(config):
        return LLMAgent(AnthropicClient(model="claude-opus-5-6"),
                        config=config, cost=CostTracker(budget_usd=5.0))

    rows = run_ablation(factory, suite_positions, configs=enumerate_configs())
    best = rows[0]                       # lowest mean_value_loss
    contrib = marginal_contributions(rows)   # what each axis level costs
    # Confirm the winner by actual play on the recipe-05 ladder.""")
