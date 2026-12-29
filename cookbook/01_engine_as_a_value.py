"""Recipe 01 — The engine as a value.

Goal: turn the Carcassonne rules engine into something an agent can reason about
cleanly. Two ideas carry the whole cookbook:

  1. States are *immutable values*. Applying an action returns a NEW state and
     never mutates the old one, so a state is safe to hash, cache, branch on, and
     hand to a search tree.
  2. Everything lives behind a tiny `Env` surface (reset / observe /
     legal_actions / step / result). Agents and the tournament harness are
     written against that surface, so the same agent runs on the local simulator
     today and a replay/live adapter tomorrow.

Run:  PYTHONPATH=. python cookbook/01_engine_as_a_value.py
"""
from __future__ import annotations

import contextlib
import io

from arena.adapters.local import LocalEnv
from arena.agents.random_agent import RandomAgent
from arena.core import encoding, engine
from arena.runner.game import play_game


@contextlib.contextmanager
def quiet():
    """Swallow the engine's stdout scoring chatter."""
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def show_immutability() -> None:
    """Applying an action returns a fresh state; the input is untouched."""
    state = engine.new_game(seed=7)
    before_hash = encoding.state_hash(state)

    with quiet():
        action = engine.legal_actions(state)[0]
        next_state = engine.apply_action(state, action)

    after_hash = encoding.state_hash(state)          # hash of the ORIGINAL
    print("immutability")
    print(f"  original unchanged after apply_action:      {before_hash == after_hash}")
    print(f"  new state differs from original:            "
          f"{encoding.state_hash(next_state) != before_hash}")
    print(f"  hash is a pure function of the state:       "
          f"{encoding.state_hash(engine.new_game(seed=7)) == before_hash}")


def play_one_game() -> None:
    """Drive a full game through the Env surface with two random agents."""
    a = RandomAgent(seed=1, name="random_A")
    b = RandomAgent(seed=2, name="random_B")

    result = play_game([a, b], seed=42, env=LocalEnv(players=2))  # already quiet

    print("\none game (random vs random, seed 42)")
    print(f"  final scores: {result['scores']}")
    print(f"  result (1=win / 0.5=draw / 0=loss): {result['result']}")
    print(f"  plies played: {result['plies']}")


def _total_meeples(state) -> int:
    """Meeples in hand + meeples on the board, summed over players (invariant)."""
    return sum(state.meeples[p] + len(state.placed_meeples[p])
               for p in range(state.players))


def check_invariants(n_games: int = 20) -> None:
    """Meeples are conserved and every game terminates.

    These are the cheap conformance checks the soak runner scales to 10k games;
    a handful inline makes this recipe self-verifying.
    """
    meeple_ok, terminate_ok = True, True
    for seed in range(n_games):
        env = LocalEnv(players=2)
        agents = [RandomAgent(seed=seed), RandomAgent(seed=seed + 1)]
        for ag in agents:
            ag.reset()

        state = env.reset(seed)
        start_total = _total_meeples(state)
        with quiet():
            plies = 0
            while not env.is_terminal():
                p = env.current_player()
                state = env.step(agents[p].act(state, env.legal_actions()))
                plies += 1

        if _total_meeples(state) != start_total:
            meeple_ok = False
        if not env.is_terminal() or plies == 0:
            terminate_ok = False

    print(f"\ninvariants over {n_games} games")
    print(f"  meeples conserved:                          {meeple_ok}")
    print(f"  every game progressed and terminated:       {terminate_ok}")


if __name__ == "__main__":
    show_immutability()
    play_one_game()
    check_invariants()
