"""Random-vs-random soak harness (arena M1 exit criterion).

Runs many full games across processes, asserting the core invariants after every
ply, and reports the final-score distribution plus throughput. This is the
10k-games-with-no-crash-or-invariant-violation gate.
"""
from __future__ import annotations

import contextlib
import io
import random
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List

from arena.core import engine

MEEPLE_POOL = 7


def _play_one(seed: int) -> Dict:
    """Play one random game, checking invariants each ply. Returns a summary."""
    rng = random.Random(seed)
    state = engine.new_game(seed=seed)
    prev_scores = list(state.scores)
    draws = 1
    plies = 0
    with contextlib.redirect_stdout(io.StringIO()):
        while not engine.is_terminal(state):
            actions = engine.legal_actions(state)
            if not actions:
                raise AssertionError(f"seed {seed}: no legal actions mid-game")
            action = rng.choice(actions)
            new_state = engine.apply_action(state, action)
            draws += len(state.deck) - len(new_state.deck)
            state = new_state
            for p in range(state.players):
                if state.meeples[p] + len(state.placed_meeples[p]) != MEEPLE_POOL:
                    raise AssertionError(f"seed {seed}: meeple conservation violated")
                if state.scores[p] < prev_scores[p]:
                    raise AssertionError(f"seed {seed}: score decreased")
            prev_scores = list(state.scores)
            plies += 1
    if state.next_tile is not None or state.deck:
        raise AssertionError(f"seed {seed}: deck not exhausted")
    if draws != engine.DRAWN_TILES:
        raise AssertionError(f"seed {seed}: {draws} tiles drawn, expected {engine.DRAWN_TILES}")
    return {"seed": seed, "scores": list(state.scores), "plies": plies}


def run_soak(n_games: int = 10_000, workers: int = 4, base_seed: int = 0) -> Dict:
    """Run ``n_games`` random games in parallel and summarize."""
    seeds = [base_seed + i for i in range(n_games)]
    start = time.time()
    results: List[Dict] = []
    if workers <= 1:
        for s in seeds:
            results.append(_play_one(s))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for r in pool.map(_play_one, seeds, chunksize=max(1, n_games // (workers * 8))):
                results.append(r)
    elapsed = time.time() - start

    all_scores = [s for r in results for s in r["scores"]]
    margins = [abs(r["scores"][0] - r["scores"][1]) for r in results]
    return {
        "n_games": n_games,
        "elapsed_s": round(elapsed, 2),
        "games_per_s": round(n_games / elapsed, 1) if elapsed else 0.0,
        "ms_per_game": round(elapsed / n_games * 1000, 2) if n_games else 0.0,
        "score_min": min(all_scores),
        "score_max": max(all_scores),
        "score_mean": round(sum(all_scores) / len(all_scores), 2),
        "mean_margin": round(sum(margins) / len(margins), 2),
        "mean_plies": round(sum(r["plies"] for r in results) / len(results), 1),
    }


if __name__ == "__main__":  # pragma: no cover
    import argparse

    ap = argparse.ArgumentParser(description="Random-vs-random soak / conformance run")
    ap.add_argument("-n", "--games", type=int, default=10_000)
    ap.add_argument("-w", "--workers", type=int, default=4)
    args = ap.parse_args()
    summary = run_soak(n_games=args.games, workers=args.workers)
    for k, v in summary.items():
        print(f"{k:>16}: {v}")
