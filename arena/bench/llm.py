"""The language-model player used by the benchmark, for any game adapter."""
from __future__ import annotations

import random
import re
from typing import List, Optional

from arena.agents.llm import LLMAgent, LLMClient
from arena.store.cache import ResponseCache
from arena.store.cost import CostTracker

#: Bump when a prompt or the contract changes: scores are comparable only within one version.
PROMPT_VERSION = "1"

CONTRACT = ("\n\nThink as much as you need. End your reply with one line in exactly this form, "
            "using the number of your chosen option:\nMOVE: <number>")

_MOVE = re.compile(r"MOVE:\s*\**\s*(\d+)\b", re.IGNORECASE)


def parse_move(text: str) -> Optional[int]:
    """The last ``MOVE: n`` in the reply, or a reply that is just a number.

    Other numbers are never read as moves: "this scores 9 points" is not move 9.
    """
    found = _MOVE.findall(text)
    if found:
        return int(found[-1])
    bare = text.strip()
    return int(bare) if bare.isdigit() else None


class BenchLLM(LLMAgent):
    """Asks a model for one option number per decision.

    A reply that names no valid option gets up to ``max_repairs`` corrections.
    After that a uniformly random legal move is played, so failing is never
    rewarded with a good move, and the failure is counted.
    """

    def __init__(self, game, client: LLMClient, cache: Optional[ResponseCache] = None,
                 cost: Optional[CostTracker] = None, max_repairs: int = 2,
                 name: Optional[str] = None):
        super().__init__(client, cache=cache, cost=cost, max_retries=max_repairs,
                         system_prompt=game.system + CONTRACT, name=name)
        self.game = game
        self.seed = 0

    def reset(self) -> None:
        super().reset()
        self._rng = random.Random(self.seed)

    def _complete_cached(self, prompt):
        """As the base class, but also returns why the model stopped."""
        key = self._cache_key(prompt)
        hit = self.cache.get(key) if self.cache is not None else None
        if hit is not None:
            return hit["text"], hit["stop_reason"], 0, 0
        c = self.client.complete(self.system_prompt, prompt, self.temperature)
        if self.cache is not None:  # before the budget check: the call is already paid for
            self.cache.put(key, {"text": c.text, "stop_reason": c.stop_reason,
                                 "input_tokens": c.input_tokens, "output_tokens": c.output_tokens})
        if self.cost is not None:
            self.cost.add(self.model, c.input_tokens, c.output_tokens)
        return c.text, c.stop_reason, c.input_tokens, c.output_tokens

    def act(self, observation, legal: List):
        base, options = self.game.prompt(observation, legal)
        if len(options) == 1:
            self.last_meta = {"asked": False}
            return options[0]
        prompt, causes, tokens_in, tokens_out, choice, reply = base, [], 0, 0, None, ""
        for _ in range(self.max_retries + 1):
            reply, stop, used_in, used_out = self._complete_cached(prompt)
            tokens_in += used_in
            tokens_out += used_out
            index = parse_move(reply)
            if index is not None and index < len(options):
                choice = options[index]
                break
            if index is not None:
                cause, why = "out_of_range", f"{index} is not one of the options 0 to {len(options) - 1}."
            elif stop == "refusal":
                cause, why = "refusal", "There was no answer."
            elif stop == "max_tokens":
                cause, why = "truncated", "It was cut off before the MOVE line. Think more briefly."
            else:
                cause, why = "malformed", "It had no line of the form MOVE: <number>."
            causes.append(cause)
            prompt = f"{base}\n\nYour previous reply could not be used. {why}"
        self.last_meta = {
            "asked": True, "n_options": len(options), "bad_replies": causes,
            "failed": choice is None, "input_tokens": tokens_in, "output_tokens": tokens_out,
            "prompt": base, "response": reply,
        }
        return self._rng.choice(options) if choice is None else choice
