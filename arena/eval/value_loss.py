"""M4 value-loss scoring over a position suite.

A *position* is a dict with at least::

    {
        "position_hash": str,
        "legal_actions": [{"action_id": str, "value": float, "label": str}, ...],
        "best_action_id": str,
        "best_value": float,
        "value_spread": float,   # best_value - worst_value (>= 0)
        "phase": str,
    }

``value_loss`` measures how much reference value an agent gave up by choosing a
particular action; ``suite_value_loss`` aggregates that (and top-move accuracy)
over a whole suite, engine-agnostically via caller-supplied callables.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional


def _value_of(action_id: str, position: dict) -> Optional[float]:
    for action in position["legal_actions"]:
        if action["action_id"] == action_id:
            return action["value"]
    return None


def value_loss(chosen_action_id: str, position: dict) -> float:
    """Return best_value - value(chosen); worst-case value_spread if unknown.

    Always non-negative.
    """
    chosen_value = _value_of(chosen_action_id, position)
    if chosen_value is None:
        # Chosen action isn't among the legal actions (shouldn't happen):
        # charge the worst-case loss.
        return float(position["value_spread"])
    loss = float(position["best_value"]) - float(chosen_value)
    return loss if loss > 0.0 else 0.0


def suite_value_loss(
    agent,
    suite: List[dict],
    decode: Callable[[dict], tuple],
    action_id_fn: Callable[[object, dict], str],
) -> dict:
    """Score ``agent`` over ``suite``.

    ``decode(position) -> (state, legal_actions)`` reconstructs the engine state
    and legal action objects for the position. ``action_id_fn(action, position)``
    maps a chosen action object back to its stable ``action_id`` string.

    Returns overall and per-phase ``mean_value_loss``, ``top_move_accuracy`` and
    ``n``.
    """
    total_loss = 0.0
    total_correct = 0
    n = 0
    per_phase: Dict[str, Dict[str, float]] = {}

    for position in suite:
        state, legal_actions = decode(position)
        chosen = agent.act(state, legal_actions)
        chosen_id = action_id_fn(chosen, position)

        loss = value_loss(chosen_id, position)
        correct = 1 if chosen_id == position["best_action_id"] else 0

        total_loss += loss
        total_correct += correct
        n += 1

        phase = position.get("phase", "unknown")
        bucket = per_phase.setdefault(
            phase, {"_loss_sum": 0.0, "_correct": 0, "n": 0}
        )
        bucket["_loss_sum"] += loss
        bucket["_correct"] += correct
        bucket["n"] += 1

    phases_out: Dict[str, Dict[str, float]] = {}
    for phase, bucket in per_phase.items():
        cnt = bucket["n"]
        phases_out[phase] = {
            "mean_value_loss": bucket["_loss_sum"] / cnt if cnt else 0.0,
            "top_move_accuracy": bucket["_correct"] / cnt if cnt else 0.0,
            "n": cnt,
        }

    return {
        "mean_value_loss": total_loss / n if n else 0.0,
        "top_move_accuracy": total_correct / n if n else 0.0,
        "n": n,
        "per_phase": phases_out,
    }


def top_move_agreement(values_a: Dict[str, float], values_b: Dict[str, float]) -> bool:
    """Whether the argmax action id agrees between two value dicts.

    Used for M4 seed-stability validation. Empty dicts are considered to agree
    only if both are empty.
    """
    if not values_a or not values_b:
        return not values_a and not values_b
    best_a = max(values_a, key=values_a.get)
    best_b = max(values_b, key=values_b.get)
    return best_a == best_b
