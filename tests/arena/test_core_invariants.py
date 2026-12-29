"""M1 property / invariant tests for the core engine layer.

These are the correctness backbone the plan calls for: move-generation
completeness/soundness against a brute-force oracle, the meeple-conservation
invariant, score monotonicity, and full-deck consumption. They run many seeded
random games and assert the invariants after every single ply.
"""
from __future__ import annotations

import contextlib
import io
import random

import pytest

from arena.core import encoding, engine
from wingedsheep.carcassonne.objects.actions.pass_action import PassAction
from wingedsheep.carcassonne.objects.actions.tile_action import TileAction
from wingedsheep.carcassonne.objects.game_phase import GamePhase
from wingedsheep.carcassonne.utils.tile_fitter import TileFitter

# Base game: each player draws from a pool of 7 meeples (normal + farmer). Big
# meeples and abbots are disabled, so this pool is the whole meeple economy.
MEEPLE_POOL = 7
DECK_SIZE = engine.DRAWN_TILES  # 71: the 72nd tile is the fixed start tile


def _brute_force_tile_positions(state):
    """Oracle: try every cell and rotation, without the engine's shortcuts.

    Cells more than one step outside the placed tiles have no neighbours, so the
    bounding box plus a margin of two covers everything.
    """
    placed = [(r, c) for r, row in enumerate(state.board) for c, t in enumerate(row) if t is not None]
    if not placed:
        return {(state.starting_position.row, state.starting_position.column, 0)}
    rows, cols = zip(*placed)
    rotated = [state.next_tile.turn(t) for t in range(4)]
    out = set()
    for r in range(min(rows) - 2, max(rows) + 3):
        for c in range(min(cols) - 2, max(cols) + 3):
            if state.get_tile(r, c) is not None:
                continue
            for t in range(4):
                if TileFitter.fits(
                    rotated[t], top=state.get_tile(r - 1, c), bottom=state.get_tile(r + 1, c),
                    left=state.get_tile(r, c - 1), right=state.get_tile(r, c + 1), game_state=state,
                ):
                    out.add((r, c, t))
    return out


@contextlib.contextmanager
def _quiet():
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def _play_game(seed, check_movegen=False):
    rng = random.Random(seed)
    state = engine.new_game(seed=seed)
    placements = 0
    # One tile is drawn into hand at construction; count remaining draws by watching
    # the deck shrink. (An unplaceable tile is discarded and a replacement drawn, so
    # total draws == DECK_SIZE while placements can be slightly fewer — see RULES.md D5.)
    draws = 1
    prev_scores = list(state.scores)
    with _quiet():
        while not engine.is_terminal(state):
            actions = engine.legal_actions(state)
            assert actions, "no legal actions in a non-terminal state"

            # Move-gen soundness+completeness vs brute-force oracle (TILES phase).
            if check_movegen and state.phase == GamePhase.TILES:
                gen = {
                    (a.coordinate.row, a.coordinate.column, a.tile_rotations)
                    for a in actions
                    if isinstance(a, TileAction)
                }
                if not any(isinstance(a, PassAction) for a in actions):
                    assert gen == _brute_force_tile_positions(state)

            action = rng.choice(actions)
            if isinstance(action, TileAction):
                placements += 1

            new_state = engine.apply_action(state, action)
            draws += len(state.deck) - len(new_state.deck)
            state = new_state

            # Invariant: meeple conservation (in hand + on board == pool) per player.
            for p in range(state.players):
                assert state.meeples[p] + len(state.placed_meeples[p]) == MEEPLE_POOL

            # Invariant: score is monotone non-decreasing per player.
            for p in range(state.players):
                assert state.scores[p] >= prev_scores[p]
            prev_scores = list(state.scores)

    # Invariant: the whole deck is consumed and every one of the 71 tiles was drawn.
    assert state.next_tile is None
    assert len(state.deck) == 0
    assert draws == DECK_SIZE
    # The placements counter matches the tiles physically on the board.
    board_tiles = sum(1 for row in state.board for cell in row if cell is not None)
    assert board_tiles == placements + 1  # plus the start tile
    return state, placements, DECK_SIZE - placements


@pytest.mark.parametrize("seed", range(12))
def test_full_game_invariants(seed):
    state, placements, discards = _play_game(seed)
    # A base game almost always places every tile; discards are rare but legal.
    assert placements > 60
    assert engine.is_terminal(state)


@pytest.mark.parametrize("seed", range(3))
def test_movegen_matches_brute_force(seed):
    """Every generated move is executable and every executable move is generated."""
    _play_game(seed, check_movegen=True)


def test_result_is_consistent_with_scores():
    state, _, _ = _play_game(123)
    res = engine.result(state)
    assert len(res) == state.players
    # Winner (if any) has the strictly-max score; draw => all tied leaders get 0.5.
    best = max(state.scores)
    leaders = [i for i, s in enumerate(state.scores) if s == best]
    if len(leaders) == 1:
        assert res[leaders[0]] == 1.0
        assert sum(res) == 1.0
    else:
        assert all(res[i] == 0.5 for i in leaders)


def test_apply_action_is_pure():
    """apply_action must not mutate its input state (immutability contract)."""
    state = engine.new_game(seed=5)
    before = encoding.state_hash(state)
    with _quiet():
        actions = engine.legal_actions(state)
        engine.apply_action(state, actions[0])
    assert encoding.state_hash(state) == before


def test_seed_determinism():
    a = engine.new_game(seed=99)
    b = engine.new_game(seed=99)
    assert encoding.state_hash(a) == encoding.state_hash(b)
    c = engine.new_game(seed=100)
    assert encoding.state_hash(a) != encoding.state_hash(c)


def test_position_hash_ignores_deck_order():
    """Two states equal in observable position but different hidden deck order
    share a position_hash but differ in state_hash."""
    import copy

    state = engine.new_game(seed=3)
    other = copy.deepcopy(state)
    # Reorder the tail of the deck (keep next_tile and the multiset identical).
    tail = other.deck[1:]
    tail.reverse()
    other.deck = other.deck[:1] + tail
    assert encoding.position_hash(state) == encoding.position_hash(other)
    if state.deck[1:] != other.deck[1:]:
        assert encoding.state_hash(state) != encoding.state_hash(other)


def test_a_game_can_run_in_one_direction_without_meeting_an_edge():
    """Regression: the 35x35 board crashed or wrapped around in lopsided games."""
    for pick in (min, max):
        for axis in (0, 1):
            s = engine.new_game(seed=axis)
            while not engine.is_terminal(s):
                legal = engine.legal_actions(s)
                tiles = [a for a in legal if isinstance(a, TileAction)]
                key = lambda a: (a.coordinate.row, a.coordinate.column)[axis]
                s = engine.apply_action(s, pick(tiles, key=key) if tiles else legal[-1])
            cells = [(r, c) for r, row in enumerate(s.board) for c, t in enumerate(row) if t]
            far = pick(cells, key=lambda rc: rc[axis])[axis]
            assert abs(far - engine.START_POSITION[axis]) > 17
            assert 0 < far < engine.BOARD_SIZE - 1


def test_games_started_in_parallel_threads_get_their_own_deck():
    from concurrent.futures import ThreadPoolExecutor

    def deck(seed):
        return [t.description for t in engine.new_game(seed=seed).deck]

    seeds = list(range(8)) * 25
    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(deck, seeds)) == [deck(s) for s in seeds]


def test_applying_an_action_leaves_the_old_state_alone():
    s = engine.new_game(seed=0)
    before = encoding.state_hash(s)
    engine.apply_action(s, engine.legal_actions(s)[0])
    assert encoding.state_hash(s) == before
