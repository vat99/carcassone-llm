"""LLM policy agent with a strict output contract (arena M5).

Design goals for v0 (deliberately a clean floor):

* **Structured output.** The observation enumerates the (optionally pruned)
  candidate moves; the model replies with the integer index of its choice. Index
  selection is robust — every presented candidate is legal by construction, so a
  parse either yields a legal move or a classifiable failure.
* **Validation + repair.** An unparseable or out-of-range reply triggers up to
  ``max_retries`` repair turns, each feeding the specific violation back.
* **Deterministic fallback.** After exhausted retries a greedy agent picks, so the
  agent always returns a legal move and can finish any game.
* **Response cache** keyed by (model, prompt hash, temperature): re-grading a
  cached position is free.
* **Cost guard**: token spend flows through a ``CostTracker`` that raises when a
  run exceeds its budget.

Illegal-move rate is a first-class metric, broken down by cause
(``malformed_output`` / ``nonexistent_index``) in each decision's metadata.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from wingedsheep.carcassonne.carcassonne_game_state import CarcassonneGameState
from wingedsheep.carcassonne.objects.actions.action import Action

from arena.agents.base import Agent
from arena.agents.greedy import GreedyAgent
from arena.obs.builder import build_observation
from arena.obs.configs import HarnessConfig, PRESETS
from arena.store.cache import ResponseCache, make_key
from arena.store.cost import CostTracker

DEFAULT_SYSTEM_PROMPT = (
    "You are an expert Carcassonne player. You are given the current board, the "
    "tile in hand, and an enumerated list of legal candidate moves. Choose the "
    "move that maximizes your final score. Reply with ONLY the integer index of "
    "your chosen move."
)


@dataclass
class Completion:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str = ""


class LLMClient:
    """Abstract completion client. Implementations return a ``Completion``."""

    model: str = "unknown"
    #: Everything besides the prompt that can change a reply (model, effort, ...).
    cache_id: str = ""

    def complete(self, system: str, prompt: str, temperature: float) -> Completion:
        raise NotImplementedError


class ScriptedClient(LLMClient):
    """Deterministic client for tests: a callable maps (system, prompt) -> reply text.

    ``responder`` receives the prompt and returns the raw reply string. Handy for
    simulating good, malformed, or out-of-range replies without any network.
    """

    def __init__(self, responder: Callable[[str], str], model: str = "scripted",
                 input_tokens: int = 100, output_tokens: int = 5):
        self.responder = responder
        self.model = model
        self._in = input_tokens
        self._out = output_tokens
        self.calls = 0

    def complete(self, system: str, prompt: str, temperature: float) -> Completion:
        self.calls += 1
        return Completion(self.responder(prompt), self._in, self._out)


def _parse_index(text: str) -> Optional[int]:
    """Extract the model's chosen index. Uses the last integer in the reply so
    chain-of-thought that ends in a number still parses."""
    matches = re.findall(r"-?\d+", text)
    if not matches:
        return None
    return int(matches[-1])


class LLMAgent(Agent):
    def __init__(
        self,
        client: LLMClient,
        config: Optional[HarnessConfig] = None,
        temperature: float = 0.0,
        cache: Optional[ResponseCache] = None,
        cost: Optional[CostTracker] = None,
        fallback: Optional[Agent] = None,
        max_retries: int = 2,
        system_prompt: Optional[str] = None,
        name: Optional[str] = None,
    ):
        super().__init__(name or f"llm[{client.model}]")
        self.client = client
        self.model = client.model
        self.config = config or PRESETS["baseline_v0"]
        self.temperature = temperature
        self.cache = cache
        self.cost = cost
        self.fallback = fallback or GreedyAgent(seed=0, name="fallback_greedy")
        self.max_retries = max_retries
        self.system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT

    def act(self, state: CarcassonneGameState, legal_actions: List[Action]) -> Action:
        started = time.time()
        obs = build_observation(state, legal_actions, self.config)
        candidates = obs["candidates"]
        base_prompt = obs["text"]

        attempts: List[Dict[str, Any]] = []
        prompt = base_prompt
        chosen: Optional[Action] = None
        illegal_cause: Optional[str] = None

        for attempt in range(self.max_retries + 1):
            reply, usage = self._complete_cached(prompt)
            attempts.append({"prompt_len": len(prompt), "reply": reply, "usage": usage})

            idx = _parse_index(reply)
            if idx is None:
                illegal_cause = "malformed_output"
                prompt = self._repair_prompt(base_prompt, reply,
                                              "Your reply did not contain an integer index.")
                continue
            if idx < 0 or idx >= len(candidates):
                illegal_cause = "nonexistent_index"
                prompt = self._repair_prompt(
                    base_prompt, reply,
                    f"Index {idx} is out of range. Choose an integer in "
                    f"[0, {len(candidates) - 1}].")
                continue

            # Valid: map the presented index back to the real action object.
            chosen = self._resolve(idx, candidates, legal_actions)
            illegal_cause = None
            break

        fallback_used = chosen is None
        if fallback_used:
            chosen = self.fallback.act(state, legal_actions)

        self.last_meta = {
            "agent_kind": "llm",
            "model": self.model,
            "config_id": self.config.config_id,
            "temperature": self.temperature,
            "n_legal": len(legal_actions),
            "n_candidates": len(candidates),
            "retries": len(attempts) - 1,
            "illegal": fallback_used,
            "illegal_cause": illegal_cause if fallback_used else None,
            "fallback_used": fallback_used,
            "input_tokens": sum(a["usage"][0] for a in attempts),
            "output_tokens": sum(a["usage"][1] for a in attempts),
            "latency_s": round(time.time() - started, 4),
            "prompt": base_prompt,
            "response": attempts[-1]["reply"] if attempts else "",
        }
        return chosen

    # --- helpers ------------------------------------------------------------
    def _cache_key(self, prompt: str) -> str:
        # The system prompt is part of the request, so it is part of the key.
        return make_key(self.client.cache_id or self.model,
                        self.system_prompt + "\x00" + prompt, self.temperature)

    def _complete_cached(self, prompt: str):
        """Return (reply_text, (input_tokens, output_tokens)), using the cache.

        A cache hit costs nothing (no client call, no token accounting). A miss
        calls the client, records cost (which may raise BudgetExceeded), and
        stores the response.
        """
        if self.cache is not None:
            key = self._cache_key(prompt)
            hit = self.cache.get(key)
            if hit is not None:
                return hit["text"], (0, 0)

        completion = self.client.complete(self.system_prompt, prompt, self.temperature)
        if self.cost is not None:
            # May raise BudgetExceeded before recording if over budget.
            self.cost.add(self.model, completion.input_tokens, completion.output_tokens)
        if self.cache is not None:
            key = self._cache_key(prompt)
            self.cache.put(key, {
                "text": completion.text,
                "input_tokens": completion.input_tokens,
                "output_tokens": completion.output_tokens,
            })
        return completion.text, (completion.input_tokens, completion.output_tokens)

    @staticmethod
    def _resolve(idx: int, candidates: List[Dict[str, Any]], legal_actions: List[Action]) -> Action:
        """Map a candidate index back to the concrete legal Action via action_id."""
        from arena.core import encoding

        target_id = candidates[idx]["action_id"]
        for action in legal_actions:
            if encoding.action_id(action) == target_id:
                return action
        # Should not happen: candidates are derived from legal_actions.
        raise KeyError(f"candidate action_id {target_id} not found among legal actions")

    @staticmethod
    def _repair_prompt(base_prompt: str, bad_reply: str, violation: str) -> str:
        return (
            f"{base_prompt}\n\n"
            f"Your previous reply was: {bad_reply!r}\n"
            f"That was rejected: {violation}\n"
            f"Reply with ONLY the integer index of a valid candidate move."
        )
