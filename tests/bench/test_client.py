"""The Claude client against a local stand-in for the API (skipped without the SDK)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

pytest.importorskip("anthropic")

from arena.agents.clients import AnthropicClient
from arena.bench import run
from arena.bench.llm import BenchLLM


@pytest.fixture
def api(monkeypatch):
    seen, reply = [], {"text": "Fine.\nMOVE: 1", "stop": "end_turn"}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            events = [
                {"type": "message_start", "message": {
                    "id": "m", "type": "message", "role": "assistant", "model": "x", "content": [],
                    "stop_reason": None, "stop_sequence": None,
                    "usage": {"input_tokens": 50, "output_tokens": 1, "cache_read_input_tokens": 400,
                              "cache_creation_input_tokens": 40}}},
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": reply["text"]}},
                {"type": "content_block_stop", "index": 0},
                {"type": "message_delta", "delta": {"stop_reason": reply["stop"], "stop_sequence": None},
                 "usage": {"output_tokens": 30}},
                {"type": "message_stop"},
            ]
            body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    yield seen, reply
    server.shutdown()


def test_request_and_usage(api):
    seen, _ = api
    out = AnthropicClient("some-model", effort="low").complete("rules", "position", 0.0)
    assert (out.text, out.stop_reason, out.input_tokens, out.output_tokens) == ("Fine.\nMOVE: 1", "end_turn", 500, 30)
    assert seen[0]["model"] == "some-model" and seen[0]["output_config"] == {"effort": "low"}
    assert "temperature" not in seen[0] and "fallbacks" not in seen[0]


def test_refusal_reaches_the_statistics(api):
    _, reply = api
    reply.update(text="", stop="refusal")
    game = run.GAMES["faraway"]
    s = game.new(0)
    me = BenchLLM(game, AnthropicClient("some-model"), max_repairs=0)
    me.reset()
    me.act(game.observe(s, 0), game.legal(s))
    assert me.meta()["bad_replies"] == ["refusal"]
