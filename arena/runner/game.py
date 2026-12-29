"""Play a single game between seated agents, with optional trace logging (M3).

This is the shared primitive the tournament harness, the soak test, and the
position-suite sampler all build on. The engine prints scoring debug lines to
stdout; we suppress them here so a tournament stays quiet.
"""
from __future__ import annotations

import contextlib
import io
from typing import Dict, List, Optional

from arena.adapters.base import Env
from arena.adapters.local import LocalEnv
from arena.core import encoding
from arena.store.traces import TraceWriter, decision_record


def play_game(
    agents: List,
    seed: int,
    env: Optional[Env] = None,
    trace_writer: Optional[TraceWriter] = None,
    game_id: Optional[str] = None,
    collect_states: bool = False,
) -> Dict:
    """Play one full game.

    ``agents[i]`` acts for player ``i``. Returns a dict with the per-player
    ``result`` (1.0/0.5/0.0), final ``scores``, ``plies``, and the ``game_id``.
    If ``collect_states`` is set, also returns the list of (state, chosen_action)
    visited — used by the position-suite sampler.
    """
    if env is None:
        env = LocalEnv(players=len(agents))
    if game_id is None:
        game_id = f"seed{seed}"

    for agent in agents:
        agent.reset()

    state = env.reset(seed)
    ply = 0
    visited = []
    with contextlib.redirect_stdout(io.StringIO()):
        while not env.is_terminal():
            player = env.current_player()
            agent = agents[player]
            legal = env.legal_actions()
            action = agent.act(state, legal)

            if collect_states:
                visited.append((state, action))

            if trace_writer is not None:
                rec = decision_record(
                    game_id=game_id,
                    seed=seed,
                    ply=ply,
                    state_hash=encoding.state_hash(state),
                    position_hash=encoding.position_hash(state),
                    player=player,
                    agent=getattr(agent, "name", "agent"),
                    legal_move_count=len(legal),
                    chosen_action_id=encoding.action_id(action),
                    chosen_action_label=encoding.action_label(action),
                    phase=state.phase.value,
                    **agent.meta(),
                )
                trace_writer.write(rec)

            state = env.step(action)
            ply += 1

    result = env.result()
    out = {
        "game_id": game_id,
        "seed": seed,
        "result": result,
        "scores": list(state.scores),
        "plies": ply,
    }
    if collect_states:
        out["visited"] = visited
    return out
