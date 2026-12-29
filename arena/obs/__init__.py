"""Observation / prompt-construction layer (arena M6)."""
from arena.obs.configs import (
    BoardEncoding,
    CandidatePruning,
    DeckKnowledge,
    HarnessConfig,
    MoveAnnotation,
    PRESETS,
    ReasoningStructure,
    TurnDecomposition,
)
from arena.obs.builder import (
    annotate_action,
    build_observation,
    prune_candidates,
    render_board,
)

__all__ = [
    "BoardEncoding",
    "CandidatePruning",
    "DeckKnowledge",
    "HarnessConfig",
    "MoveAnnotation",
    "PRESETS",
    "ReasoningStructure",
    "TurnDecomposition",
    "annotate_action",
    "build_observation",
    "prune_candidates",
    "render_board",
]
