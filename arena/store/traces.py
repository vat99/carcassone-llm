"""JSONL trace storage: one JSON record per decision.

A trace file holds one JSON object per line. Multiple games can append to the
same file. Use ``TraceWriter`` to write records and ``read_traces`` to stream
them back.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterator


class TraceWriter:
    """Append JSONL records to a file, one JSON object per line.

    By default opens in append mode so multiple games can share a file. Pass
    ``overwrite=True`` to truncate the file first. Parent directories are
    created automatically.

    ``flush_every`` controls how often the underlying buffer is flushed: after
    every N writes. Use ``flush_every=1`` (the default) for durable, line-by-line
    writes.
    """

    def __init__(self, path, flush_every: int = 1, overwrite: bool = False):
        self.path = os.fspath(path)
        self.flush_every = max(1, int(flush_every))
        parent = os.path.dirname(os.path.abspath(self.path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        mode = "w" if overwrite else "a"
        self._fh = open(self.path, mode, encoding="utf-8")
        self._since_flush = 0
        self._closed = False

    def write(self, record: Dict[str, Any]) -> None:
        """Append one record as a JSON line."""
        if self._closed:
            raise ValueError("write() on a closed TraceWriter")
        line = json.dumps(record, ensure_ascii=False, sort_keys=False)
        self._fh.write(line)
        self._fh.write("\n")
        self._since_flush += 1
        if self._since_flush >= self.flush_every:
            self._fh.flush()
            self._since_flush = 0

    def close(self) -> None:
        if self._closed:
            return
        try:
            self._fh.flush()
            self._fh.close()
        finally:
            self._closed = True

    def __enter__(self) -> "TraceWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self):  # best-effort cleanup
        try:
            self.close()
        except Exception:
            pass


def decision_record(
    *,
    game_id,
    seed,
    ply,
    state_hash,
    position_hash,
    player,
    agent,
    legal_move_count,
    chosen_action_id,
    chosen_action_label,
    phase,
    **extra: Any,
) -> Dict[str, Any]:
    """Build a normalized decision record dict.

    The fixed fields describe the decision point; ``**extra`` merges in any
    additional fields (LLM agents add prompt/response/tokens/latency/cost).
    Extras override nothing implicitly — they are added on top of the base keys,
    so passing a key that collides with a base field will overwrite it.
    """
    record: Dict[str, Any] = {
        "game_id": game_id,
        "seed": seed,
        "ply": ply,
        "state_hash": state_hash,
        "position_hash": position_hash,
        "player": player,
        "agent": agent,
        "legal_move_count": legal_move_count,
        "chosen_action_id": chosen_action_id,
        "chosen_action_label": chosen_action_label,
        "phase": phase,
    }
    record.update(extra)
    return record


def read_traces(path) -> Iterator[Dict[str, Any]]:
    """Yield parsed records from a JSONL trace file.

    Blank lines are skipped. Each non-blank line is parsed as JSON.
    """
    path = os.fspath(path)
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)
