"""Per-decision evaluation of an agent over a position suite (arena M4/M6).

Running an agent over the suite costs a few hundred decisions instead of hundreds
of games, which is what makes the M6 ablation sweep affordable.
"""
from __future__ import annotations

from typing import Callable, Dict, List

from arena.core import encoding
from arena.eval.suite import decode
from arena.eval.value_loss import suite_value_loss


def _action_id_fn(action, position=None) -> str:
    return encoding.action_id(action)


def evaluate_agent_on_suite(agent, positions: List[Dict]) -> Dict:
    """Return mean value loss, top-move accuracy, and per-phase breakdown."""
    return suite_value_loss(agent, positions, decode=decode, action_id_fn=_action_id_fn)


def evaluate_config(
    agent_factory: Callable[[], object],
    positions: List[Dict],
) -> Dict:
    """Evaluate a freshly-built agent (e.g. an LLMAgent for a given HarnessConfig)."""
    agent = agent_factory()
    return evaluate_agent_on_suite(agent, positions)
