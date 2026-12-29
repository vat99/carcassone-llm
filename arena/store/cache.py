"""Persistent response cache keyed by (model, prompt_hash, temperature).

Backed by sqlite3 so the cache survives across processes. Values are arbitrary
JSON-serializable dicts.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
from typing import Any, Dict, Optional


def make_key(model: str, prompt: str, temperature: float) -> str:
    """Return a stable sha256 hex key for a (model, prompt, temperature) triple.

    The prompt is hashed and combined with the model name and a normalized
    temperature so the key is stable across processes and runs.
    """
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    # Normalize temperature to a fixed representation so 0.7 and 0.70 collide.
    temp_repr = format(float(temperature), ".6f")
    material = f"{model}\x00{prompt_hash}\x00{temp_repr}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


class ResponseCache:
    """A persistent key->dict cache backed by sqlite3.

    ``hits`` and ``misses`` count lookups made through this instance (they are
    not persisted). Use ``get``/``put`` with an explicit key, or the convenience
    ``get_or_none``/``store`` that build the key from (model, prompt, temperature).
    """

    def __init__(self, path):
        self.path = os.fspath(path)
        parent = os.path.dirname(os.path.abspath(self.path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._lock = threading.Lock()
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS cache ("
            "key TEXT PRIMARY KEY, "
            "value TEXT NOT NULL)"
        )
        self._conn.commit()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM cache WHERE key = ?", (key,)
            ).fetchone()
            if row is None:
                self.misses += 1
                return None
            self.hits += 1
        return json.loads(row[0])

    def put(self, key: str, value: Dict[str, Any]) -> None:
        payload = json.dumps(value, ensure_ascii=False)
        with self._lock:
            self._conn.execute(
                "INSERT INTO cache (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, payload),
            )
            self._conn.commit()

    def __contains__(self, key: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM cache WHERE key = ?", (key,)
        ).fetchone()
        return row is not None

    def get_or_none(
        self, model: str, prompt: str, temperature: float
    ) -> Optional[Dict[str, Any]]:
        return self.get(make_key(model, prompt, temperature))

    def store(
        self, model: str, prompt: str, temperature: float, value: Dict[str, Any]
    ) -> None:
        self.put(make_key(model, prompt, temperature), value)

    def close(self) -> None:
        try:
            self._conn.commit()
        finally:
            self._conn.close()

    def __enter__(self) -> "ResponseCache":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
