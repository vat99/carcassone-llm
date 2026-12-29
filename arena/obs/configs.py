"""Config-driven observation harness variants (arena M6).

The observation layer turns a game state + legal actions into a prompt-ready
observation (text block + structured candidate list) for an LLM agent. Rather
than hard-coding one prompt format, every meaningful choice is lifted onto an
axis of a :class:`HarnessConfig`. A variant is then *data* (a config object),
not a code branch, so the arena can sweep the cross-product of axes, cache by
``config_id``, and record which variant produced each decision in a trace.

The six axes (from the M6 plan):

* ``board_encoding``      - how the board is rendered as text.
* ``deck_knowledge``      - whether the remaining-tile multiset is disclosed.
* ``move_annotation``     - how much per-move analysis is attached.
* ``candidate_pruning``   - whether the candidate list is capped (top-k).
* ``turn_decomposition``  - one call per turn vs. a tile call then a meeple call.
* ``reasoning_structure`` - the answer protocol requested of the model.

Each enum is ``str``-valued so a config round-trips through JSON as plain
strings (``to_dict``/``from_dict``) and so ``config_id`` is a deterministic
function of ordinary strings.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict


class BoardEncoding(str, Enum):
    ASCII_GRID = "ascii_grid"
    COORD_LIST = "coord_list"
    FEATURE_CENTRIC = "feature_centric"


class DeckKnowledge(str, Enum):
    NONE = "none"
    REMAINING_COUNTS = "remaining_counts"


class MoveAnnotation(str, Enum):
    NONE = "none"
    SCORE_DELTA = "score_delta"
    #: FULL = score delta + opponent delta + blocking/meeple-freed signals.
    FULL = "full"


class CandidatePruning(str, Enum):
    ALL = "all"
    TOP_K = "top_k"


class TurnDecomposition(str, Enum):
    SINGLE_CALL = "single_call"
    TILE_THEN_MEEPLE = "tile_then_meeple"


class ReasoningStructure(str, Enum):
    DIRECT = "direct"
    COT = "cot"
    PROPOSE_3_THEN_RANK = "propose_3_then_rank"


# --- Short codes for a compact, human-scannable config_id -------------------
# Each axis value maps to a stable 2-char code. The code prefix makes a
# config_id eyeball-able ("ac-nk-sd-al-sc-di-...") while the sha suffix keeps it
# collision-free and pins the exact field values (including top_k).
_CODES: Dict[Enum, str] = {
    BoardEncoding.ASCII_GRID: "ac",
    BoardEncoding.COORD_LIST: "co",
    BoardEncoding.FEATURE_CENTRIC: "fc",
    DeckKnowledge.NONE: "nk",
    DeckKnowledge.REMAINING_COUNTS: "rc",
    MoveAnnotation.NONE: "na",
    MoveAnnotation.SCORE_DELTA: "sd",
    MoveAnnotation.FULL: "fu",
    CandidatePruning.ALL: "al",
    CandidatePruning.TOP_K: "tk",
    TurnDecomposition.SINGLE_CALL: "sc",
    TurnDecomposition.TILE_THEN_MEEPLE: "tm",
    ReasoningStructure.DIRECT: "di",
    ReasoningStructure.COT: "ct",
    ReasoningStructure.PROPOSE_3_THEN_RANK: "p3",
}


@dataclass(frozen=True)
class HarnessConfig:
    """An immutable observation-harness variant (one point in the axis space)."""

    board_encoding: BoardEncoding = BoardEncoding.COORD_LIST
    deck_knowledge: DeckKnowledge = DeckKnowledge.NONE
    move_annotation: MoveAnnotation = MoveAnnotation.SCORE_DELTA
    candidate_pruning: CandidatePruning = CandidatePruning.ALL
    top_k: int = 16
    turn_decomposition: TurnDecomposition = TurnDecomposition.SINGLE_CALL
    reasoning_structure: ReasoningStructure = ReasoningStructure.DIRECT

    def __post_init__(self) -> None:
        # Coerce raw strings (e.g. from from_dict) into the proper enum members so
        # equality, codes, and rendering all behave uniformly.
        object.__setattr__(self, "board_encoding", BoardEncoding(self.board_encoding))
        object.__setattr__(self, "deck_knowledge", DeckKnowledge(self.deck_knowledge))
        object.__setattr__(self, "move_annotation", MoveAnnotation(self.move_annotation))
        object.__setattr__(
            self, "candidate_pruning", CandidatePruning(self.candidate_pruning)
        )
        object.__setattr__(
            self, "turn_decomposition", TurnDecomposition(self.turn_decomposition)
        )
        object.__setattr__(
            self, "reasoning_structure", ReasoningStructure(self.reasoning_structure)
        )
        object.__setattr__(self, "top_k", int(self.top_k))

    # --- Identity -----------------------------------------------------------
    @property
    def config_id(self) -> str:
        """A short, deterministic id for this config.

        Form: ``<axis codes>[k<k>]-<sha8>``. Stable across processes and Python
        runs (plain-string sha256, no object ids), so it is safe as a cache-key
        component and as a trace field. ``top_k`` is only folded into the code
        prefix when pruning is actually TOP_K, but it is always part of the
        hashed payload, so two configs that differ only in an *inactive* top_k
        still hash differently (the config value is preserved faithfully).
        """
        codes = [
            _CODES[self.board_encoding],
            _CODES[self.deck_knowledge],
            _CODES[self.move_annotation],
            _CODES[self.candidate_pruning],
            _CODES[self.turn_decomposition],
            _CODES[self.reasoning_structure],
        ]
        prefix = "-".join(codes)
        if self.candidate_pruning == CandidatePruning.TOP_K:
            prefix += f"-k{self.top_k}"
        payload = "|".join(
            [
                self.board_encoding.value,
                self.deck_knowledge.value,
                self.move_annotation.value,
                self.candidate_pruning.value,
                str(self.top_k),
                self.turn_decomposition.value,
                self.reasoning_structure.value,
            ]
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]
        return f"{prefix}-{digest}"

    # --- Serialization ------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        """Plain JSON-able dict (enum members become their string values)."""
        return {
            "board_encoding": self.board_encoding.value,
            "deck_knowledge": self.deck_knowledge.value,
            "move_annotation": self.move_annotation.value,
            "candidate_pruning": self.candidate_pruning.value,
            "top_k": self.top_k,
            "turn_decomposition": self.turn_decomposition.value,
            "reasoning_structure": self.reasoning_structure.value,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HarnessConfig":
        """Inverse of :meth:`to_dict`; unknown keys are ignored, missing keys default."""
        known = {
            "board_encoding",
            "deck_knowledge",
            "move_annotation",
            "candidate_pruning",
            "top_k",
            "turn_decomposition",
            "reasoning_structure",
        }
        kwargs = {k: v for k, v in data.items() if k in known}
        return cls(**kwargs)


# --- Named presets ----------------------------------------------------------
PRESETS: Dict[str, HarnessConfig] = {
    # Barest possible prompt: ascii board, no deck, no move analysis, every
    # legal move listed, one call, answer directly.
    "minimal": HarnessConfig(
        board_encoding=BoardEncoding.ASCII_GRID,
        deck_knowledge=DeckKnowledge.NONE,
        move_annotation=MoveAnnotation.NONE,
        candidate_pruning=CandidatePruning.ALL,
        turn_decomposition=TurnDecomposition.SINGLE_CALL,
        reasoning_structure=ReasoningStructure.DIRECT,
    ),
    # Everything on: feature-centric view, remaining-tile counts, full move
    # annotation, top-16 pruning, split tile/meeple sub-calls, propose-then-rank.
    "rich": HarnessConfig(
        board_encoding=BoardEncoding.FEATURE_CENTRIC,
        deck_knowledge=DeckKnowledge.REMAINING_COUNTS,
        move_annotation=MoveAnnotation.FULL,
        candidate_pruning=CandidatePruning.TOP_K,
        top_k=16,
        turn_decomposition=TurnDecomposition.TILE_THEN_MEEPLE,
        reasoning_structure=ReasoningStructure.PROPOSE_3_THEN_RANK,
    ),
    # First real baseline: coord-list board, no deck, score-delta only, all
    # moves, single call, direct answer.
    "baseline_v0": HarnessConfig(
        board_encoding=BoardEncoding.COORD_LIST,
        deck_knowledge=DeckKnowledge.NONE,
        move_annotation=MoveAnnotation.SCORE_DELTA,
        candidate_pruning=CandidatePruning.ALL,
        turn_decomposition=TurnDecomposition.SINGLE_CALL,
        reasoning_structure=ReasoningStructure.DIRECT,
    ),
}
