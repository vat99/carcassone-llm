"""Deep-MCTS reference values for positions (arena M4).

For a position we run MCTS at a high simulation budget across several seeds and
average the per-action values. The output is the record the value-loss scorer
consumes, plus a seed-stability figure (top-move agreement across seeds) used to
validate that the budget is high enough — the plan's ~85% agreement gate.
"""
from __future__ import annotations

import contextlib
import io
from typing import Dict, List, Optional

from wingedsheep.carcassonne.carcassonne_game_state import CarcassonneGameState

from arena.agents.mcts import MCTSAgent
from arena.core import encoding, engine


def reference_values(
    state: CarcassonneGameState,
    simulations: int = 1600,
    seeds: Optional[List[int]] = None,
) -> Dict:
    """Average MCTS action-values over ``seeds`` determinizations.

    Returns a position-record dict:
        {legal_actions: [{action_id, label, value}], best_action_id, best_value,
         value_spread, top_move_stability, seeds, simulations}
    """
    if seeds is None:
        seeds = [1, 2, 3]

    legal = engine.legal_actions(state)
    labels = {encoding.action_id(a): encoding.action_label(a) for a in legal}

    per_seed_values: List[Dict[str, float]] = []
    per_seed_best: List[str] = []
    with contextlib.redirect_stdout(io.StringIO()):
        for s in seeds:
            agent = MCTSAgent(simulations=simulations, seed=s)
            ev = agent.evaluate(state, legal)
            per_seed_values.append(ev["values"])
            per_seed_best.append(ev["best_action_id"])

    # Average value per action across seeds (missing -> skip in its own average).
    action_ids = list(labels.keys())
    avg_values: Dict[str, float] = {}
    for aid in action_ids:
        vals = [pv[aid] for pv in per_seed_values if aid in pv]
        avg_values[aid] = sum(vals) / len(vals) if vals else 0.0

    best_action_id = max(avg_values, key=avg_values.get)
    best_value = avg_values[best_action_id]
    spread = max(avg_values.values()) - min(avg_values.values()) if avg_values else 0.0

    # Seed stability: fraction of seeds whose top move equals the averaged top move.
    stability = sum(1 for b in per_seed_best if b == best_action_id) / len(per_seed_best)

    return {
        "legal_actions": [
            {"action_id": aid, "label": labels[aid], "value": avg_values[aid]}
            for aid in action_ids
        ],
        "best_action_id": best_action_id,
        "best_value": best_value,
        "value_spread": spread,
        "top_move_stability": stability,
        "seeds": list(seeds),
        "simulations": simulations,
    }
