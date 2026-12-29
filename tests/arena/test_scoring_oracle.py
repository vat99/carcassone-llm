"""Engine scores must match an independently written scorer after every ply."""
import contextlib
import io
import random

import pytest

from arena.agents.heuristic import HeuristicAgent
from arena.core import engine
from wingedsheep.carcassonne.objects.game_phase import GamePhase

from tests.arena.bga_oracle import Oracle


def _compare(seed, chooser):
    state = engine.new_game(seed=seed)
    oracle = Oracle(state)
    with contextlib.redirect_stdout(io.StringIO()):
        while not engine.is_terminal(state):
            action = chooser(state, engine.legal_actions(state))
            player, meeple = state.current_player, state.phase == GamePhase.MEEPLES
            state = engine.apply_action(state, action)
            oracle.step(player, action, meeple, engine.is_terminal(state))
            assert state.scores == oracle.scores
            for p in range(2):
                assert 7 - state.meeples[p] == oracle.on_board(p)


@pytest.mark.parametrize("seed", range(40))
def test_random_games_match_oracle(seed):
    rng = random.Random(seed)
    _compare(seed, lambda s, legal: rng.choice(legal))


@pytest.mark.parametrize("seed", range(4))
def test_sensible_games_match_oracle(seed):
    _compare(seed, HeuristicAgent(seed=seed).act)
