"""Recipe 03 — Observations and the output contract.

An LLM can't see a `CarcassonneGameState`; it sees text. And it can't hand you an
`Action` object; it hands you a string. The observation layer bridges both gaps,
and the design choice that makes the whole thing robust is the **output
contract**:

    We enumerate the legal candidate moves and ask the model for the INTEGER
    INDEX of its choice.

Because every presented candidate is legal by construction, a reply either
selects a legal move or is a *classifiable* failure (malformed / out-of-range) —
never a subtly illegal move we have to detect. Index-selection is the single
most important robustness decision in the Claude agent (recipe 04).

The prompt itself is not hard-coded. Every meaningful rendering choice is an axis
of a `HarnessConfig` (board encoding, deck knowledge, move annotation, candidate
pruning, turn decomposition, reasoning structure). A "variant" is therefore data,
not a code branch — which is what lets recipe 06 sweep the cross-product.

Run:  PYTHONPATH=. python cookbook/03_observations_and_output_contract.py
"""
from __future__ import annotations

from arena.core import engine
from arena.obs.builder import build_observation
from arena.obs.configs import PRESETS


def show_observation(preset_name: str, state, legal) -> None:
    config = PRESETS[preset_name]
    obs = build_observation(state, legal, config)
    text, candidates = obs["text"], obs["candidates"]

    print("=" * 70)
    print(f"preset '{preset_name}'  (config_id = {config.config_id})")
    print("=" * 70)
    print(text[:900] + ("\n  ...(truncated)..." if len(text) > 900 else ""))
    print(f"\n  {len(candidates)} candidates presented; each has a stable action_id.")
    print(f"  candidate[0] = {candidates[0]}")


if __name__ == "__main__":
    # Advance a few plies so the board is non-trivial and there are meeple choices.
    state = engine.new_game(seed=3)
    for _ in range(6):
        legal = engine.legal_actions(state)
        state = engine.apply_action(state, legal[0])

    legal = engine.legal_actions(state)
    print(f"position: {len(legal)} legal actions, phase={state.phase.value}\n")

    # The barest possible prompt vs. the first real baseline. Same contract,
    # different amount of scaffolding.
    show_observation("minimal", state, legal)
    print()
    show_observation("baseline_v0", state, legal)

    print("\nThe contract in one sentence: the model replies with an index in")
    print(f"[0, {len(legal) - 1}]; we map that index back to the real Action via")
    print("its action_id. Recipe 04 builds the agent around exactly this.")
