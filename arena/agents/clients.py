"""Claude client for the LLM agents.

Kept separate from ``llm.py`` so the arena and its tests run without any AI
package installed. ``anthropic`` is imported only when a client is built.
"""
from __future__ import annotations

from typing import Optional

from arena.agents.llm import Completion, LLMClient


class AnthropicClient(LLMClient):
    """One prompt in, one reply out, over the Anthropic Messages API.

    Credentials come from the environment (``ANTHROPIC_API_KEY`` or a profile
    from ``ant auth login``). The SDK retries rate limits and server errors
    itself; anything it still raises propagates, because a network failure must
    never be recorded as a bad move by the model.

    No fallback model is configured on purpose: a benchmark score has to belong
    to the model being tested. A refusal is reported as a failed decision.
    """

    def __init__(
        self,
        model: str = "claude-opus-5-6",
        effort: Optional[str] = None,
        max_tokens: int = 16000,
        max_retries: int = 6,
    ):
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("Claude agents need the SDK: pip install anthropic") from exc
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.cache_id = f"{model}|effort={effort}|max_tokens={max_tokens}"
        self._client = anthropic.Anthropic(max_retries=max_retries)

    def complete(self, system: str, prompt: str, temperature: float) -> Completion:
        """``temperature`` is ignored: current Claude models reject it."""
        request = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": prompt}],
        )
        if self.effort is not None:
            request["output_config"] = {"effort": self.effort}
        with self._client.messages.stream(**request) as stream:
            message = stream.get_final_message()
        usage = message.usage
        # Cached tokens are billed here at the full input rate, so the budget
        # guard errs on the side of stopping early.
        tokens_in = (usage.input_tokens + (usage.cache_read_input_tokens or 0)
                     + round(1.25 * (usage.cache_creation_input_tokens or 0)))
        text = "".join(b.text for b in message.content if b.type == "text")
        return Completion(text, tokens_in, usage.output_tokens, message.stop_reason or "")
