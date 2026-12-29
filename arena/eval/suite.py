"""Position-suite construction (arena M4).

Positions are sampled from self-play at mixed strength, stratified by game phase,
scored with deep MCTS, flat positions filtered out, then split train/dev/test.

Reconstruction trick: instead of serializing (and later deserializing) a full
game state, each position stores ``(seed, path)`` — the seed and the ordered list
of ``action_id``s taken to reach it. ``reconstruct`` replays them, which yields
the exact state because move generation is deterministic given the state. This is
also what ``decode`` returns for the value-loss scorer.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import random
from typing import Callable, Dict, List, Optional, Tuple

from wingedsheep.carcassonne.carcassonne_game_state import CarcassonneGameState

from arena.agents.greedy import GreedyAgent
from arena.agents.heuristic import HeuristicAgent
from arena.agents.random_agent import RandomAgent
from arena.core import encoding, engine
from arena.eval.reference import reference_values


# --- phase labelling --------------------------------------------------------
def phase_label(state: CarcassonneGameState) -> str:
    """Opening / early / late midgame / endgame by fraction of tiles placed."""
    placed = sum(1 for row in state.board for cell in row if cell is not None)
    frac = placed / engine.BASE_DECK_SIZE
    if frac < 0.15:
        return "opening"
    if frac < 0.5:
        return "early_midgame"
    if frac < 0.85:
        return "late_midgame"
    return "endgame"


# --- reconstruction ---------------------------------------------------------
def reconstruct(seed: int, path: List[str]) -> CarcassonneGameState:
    """Replay ``path`` (action_ids) from ``new_game(seed)`` to rebuild a state."""
    state = engine.new_game(seed=seed)
    with contextlib.redirect_stdout(io.StringIO()):
        for target_id in path:
            legal = engine.legal_actions(state)
            action = next(a for a in legal if encoding.action_id(a) == target_id)
            state = engine.apply_action(state, action)
    return state


def decode(position: Dict) -> Tuple[CarcassonneGameState, List]:
    """(state, legal_actions) for a stored position — the value-loss `decode`."""
    state = reconstruct(position["seed"], position["path"])
    return state, engine.legal_actions(state)


# --- sampling ---------------------------------------------------------------
def _mixed_agents(rng: random.Random) -> List:
    """A mixed-strength roster so sampled positions span skill levels."""
    return [
        RandomAgent(seed=rng.randint(0, 10_000)),
        GreedyAgent(seed=rng.randint(0, 10_000)),
        HeuristicAgent(seed=rng.randint(0, 10_000)),
    ]


def sample_candidate_positions(
    n_games: int = 20,
    base_seed: int = 0,
    sample_prob: float = 0.15,
    min_legal: int = 3,
    rng: Optional[random.Random] = None,
) -> List[Dict]:
    """Play mixed-strength self-play games, snapshotting some decision points.

    Each snapshot records ``seed`` and the ``path`` of action_ids to reach it, plus
    a provisional phase label. Only decisions with at least ``min_legal`` legal
    moves are kept (a forced move measures nothing).
    """
    if rng is None:
        rng = random.Random(base_seed)
    positions: List[Dict] = []
    seen_paths = set()

    for g in range(n_games):
        seed = base_seed + g
        agents = _mixed_agents(rng)
        for a in agents:
            a.reset()
        state = engine.new_game(seed=seed)
        path: List[str] = []
        with contextlib.redirect_stdout(io.StringIO()):
            while not engine.is_terminal(state):
                legal = engine.legal_actions(state)
                player = state.current_player
                agent = agents[player % len(agents)]

                if len(legal) >= min_legal and rng.random() < sample_prob:
                    key = (seed, tuple(path))
                    if key not in seen_paths:
                        seen_paths.add(key)
                        positions.append({
                            "seed": seed,
                            "path": list(path),
                            "phase": phase_label(state),
                            "source": "self_play",
                            "n_legal": len(legal),
                        })

                action = agent.act(state, legal)
                path.append(encoding.action_id(action))
                state = engine.apply_action(state, action)
    return positions


def score_positions(
    positions: List[Dict],
    simulations: int = 1600,
    seeds: Optional[List[int]] = None,
    min_spread: float = 0.05,
    progress: Optional[Callable[[int, int], None]] = None,
) -> List[Dict]:
    """Attach deep-MCTS reference values; drop positions with flat value spread."""
    scored: List[Dict] = []
    for i, pos in enumerate(positions):
        state, _ = decode(pos)
        ref = reference_values(state, simulations=simulations, seeds=seeds)
        if ref["value_spread"] < min_spread:
            continue  # flat position measures nothing — filter out
        record = dict(pos)
        record.update(ref)
        record["position_hash"] = encoding.position_hash(state)
        scored.append(record)
        if progress:
            progress(i + 1, len(positions))
    return scored


def split_suite(
    positions: List[Dict],
    ratios: Tuple[float, float, float] = (0.6, 0.2, 0.2),
    seed: int = 0,
) -> Dict[str, List[Dict]]:
    """Deterministic train/dev/test split (prompt opt touches train+dev only)."""
    rng = random.Random(seed)
    shuffled = list(positions)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * ratios[0])
    n_dev = int(n * ratios[1])
    return {
        "train": shuffled[:n_train],
        "dev": shuffled[n_train:n_train + n_dev],
        "test": shuffled[n_train + n_dev:],
    }


def build_suite(
    n_games: int = 20,
    simulations: int = 1600,
    ref_seeds: Optional[List[int]] = None,
    min_spread: float = 0.05,
    base_seed: int = 0,
    progress: Optional[Callable[[int, int], None]] = None,
) -> Dict:
    """End-to-end suite build: sample -> score+filter -> split."""
    candidates = sample_candidate_positions(n_games=n_games, base_seed=base_seed)
    scored = score_positions(candidates, simulations=simulations, seeds=ref_seeds,
                             min_spread=min_spread, progress=progress)
    split = split_suite(scored)
    stabilities = [p["top_move_stability"] for p in scored]
    return {
        "meta": {
            "n_candidates": len(candidates),
            "n_scored": len(scored),
            "simulations": simulations,
            "min_spread": min_spread,
            "mean_top_move_stability": (
                sum(stabilities) / len(stabilities) if stabilities else 0.0),
        },
        **split,
    }


def save_suite(suite: Dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(suite, fh, indent=2)


def load_suite(path: str) -> Dict:
    with open(path) as fh:
        return json.load(fh)
