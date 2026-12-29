"""Harness ablation matrix over the position suite (arena M6 scaffolding).

A variant is a ``HarnessConfig`` (data, not a code branch), so the matrix is just
a product over axis levels. Each config is evaluated on the suite via
per-decision value loss — cheap and parallel — and the marginal contribution of
each axis level is reported. The top configs are then meant to be confirmed by
actual play against the MCTS ladder (M6 exit).
"""
from __future__ import annotations

import itertools
from typing import Callable, Dict, List, Optional

from arena.obs.configs import (
    BoardEncoding,
    CandidatePruning,
    DeckKnowledge,
    HarnessConfig,
    MoveAnnotation,
    ReasoningStructure,
    TurnDecomposition,
)
from arena.runner.positions import evaluate_agent_on_suite

# The full axis grid from the plan. A fractional design / successive halving can
# subset this; the default enumerates the cross product.
AXES = {
    "board_encoding": list(BoardEncoding),
    "deck_knowledge": list(DeckKnowledge),
    "move_annotation": list(MoveAnnotation),
    "candidate_pruning": list(CandidatePruning),
    "turn_decomposition": list(TurnDecomposition),
    "reasoning_structure": list(ReasoningStructure),
}


def enumerate_configs(axes: Optional[Dict] = None) -> List[HarnessConfig]:
    axes = axes or AXES
    keys = list(axes.keys())
    configs = []
    for combo in itertools.product(*(axes[k] for k in keys)):
        configs.append(HarnessConfig(**dict(zip(keys, combo))))
    return configs


def run_ablation(
    agent_factory: Callable[[HarnessConfig], object],
    suite_positions: List[Dict],
    configs: Optional[List[HarnessConfig]] = None,
) -> List[Dict]:
    """Evaluate each config on the suite.

    ``agent_factory(config)`` builds the agent under test for that config (e.g. an
    ``LLMAgent`` bound to the config). Returns rows sorted by mean value loss asc.
    """
    if configs is None:
        configs = enumerate_configs()
    rows = []
    for config in configs:
        agent = agent_factory(config)
        result = evaluate_agent_on_suite(agent, suite_positions)
        rows.append({
            "config_id": config.config_id,
            "config": config.to_dict(),
            "mean_value_loss": result["mean_value_loss"],
            "top_move_accuracy": result["top_move_accuracy"],
            "n": result["n"],
        })
    rows.sort(key=lambda r: r["mean_value_loss"])
    return rows


def marginal_contributions(rows: List[Dict]) -> Dict[str, Dict[str, float]]:
    """Mean value loss per axis level, marginalized over the other axes.

    "Removing deck counts costs X value loss" is read off the difference between
    the two ``deck_knowledge`` levels here.
    """
    out: Dict[str, Dict[str, float]] = {}
    for axis in AXES:
        by_level: Dict[str, List[float]] = {}
        for row in rows:
            level = row["config"][axis]
            by_level.setdefault(level, []).append(row["mean_value_loss"])
        out[axis] = {
            level: sum(v) / len(v) for level, v in by_level.items()
        }
    return out
