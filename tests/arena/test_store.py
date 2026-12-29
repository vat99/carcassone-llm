"""Tests for arena.store: traces, cache, cost."""

from __future__ import annotations

import warnings

import pytest

from arena.store.traces import TraceWriter, decision_record, read_traces
from arena.store.cache import ResponseCache, make_key
from arena.store.cost import BudgetExceeded, CostTracker, PRICES


# --------------------------------------------------------------------------
# traces
# --------------------------------------------------------------------------

def _sample_records(n):
    return [
        decision_record(
            game_id="g1",
            seed=42,
            ply=i,
            state_hash=f"s{i}",
            position_hash=f"p{i}",
            player=i % 2,
            agent="random",
            legal_move_count=i + 1,
            chosen_action_id=i * 10,
            chosen_action_label=f"move-{i}",
            phase="tile",
        )
        for i in range(n)
    ]


def test_trace_writer_write_and_read_roundtrip(tmp_path):
    path = tmp_path / "traces.jsonl"
    records = _sample_records(5)
    w = TraceWriter(path)
    for r in records:
        w.write(r)
    w.close()

    read_back = list(read_traces(path))
    assert read_back == records


def test_trace_writer_context_manager(tmp_path):
    path = tmp_path / "sub" / "dir" / "traces.jsonl"  # parent dirs auto-created
    records = _sample_records(3)
    with TraceWriter(path) as w:
        for r in records:
            w.write(r)
    assert list(read_traces(path)) == records


def test_trace_writer_appends_across_instances(tmp_path):
    path = tmp_path / "traces.jsonl"
    first = _sample_records(2)
    second = _sample_records(3)

    with TraceWriter(path) as w:
        for r in first:
            w.write(r)
    with TraceWriter(path) as w:  # default append mode
        for r in second:
            w.write(r)

    assert list(read_traces(path)) == first + second


def test_trace_writer_overwrite_truncates(tmp_path):
    path = tmp_path / "traces.jsonl"
    with TraceWriter(path) as w:
        for r in _sample_records(4):
            w.write(r)

    fresh = _sample_records(2)
    with TraceWriter(path, overwrite=True) as w:
        for r in fresh:
            w.write(r)

    assert list(read_traces(path)) == fresh


def test_trace_writer_flush_every(tmp_path):
    path = tmp_path / "traces.jsonl"
    records = _sample_records(6)
    with TraceWriter(path, flush_every=3) as w:
        for r in records:
            w.write(r)
    assert list(read_traces(path)) == records


def test_decision_record_keys_and_extras():
    rec = decision_record(
        game_id="g",
        seed=1,
        ply=0,
        state_hash="sh",
        position_hash="ph",
        player=0,
        agent="llm",
        legal_move_count=7,
        chosen_action_id=3,
        chosen_action_label="place",
        phase="meeple",
        prompt="hello",
        response="world",
        tokens=123,
        latency=0.5,
        cost=0.01,
    )
    expected_base = {
        "game_id",
        "seed",
        "ply",
        "state_hash",
        "position_hash",
        "player",
        "agent",
        "legal_move_count",
        "chosen_action_id",
        "chosen_action_label",
        "phase",
    }
    assert expected_base.issubset(rec.keys())
    # base values
    assert rec["game_id"] == "g"
    assert rec["legal_move_count"] == 7
    assert rec["phase"] == "meeple"
    # extras merged
    assert rec["prompt"] == "hello"
    assert rec["response"] == "world"
    assert rec["tokens"] == 123
    assert rec["latency"] == 0.5
    assert rec["cost"] == 0.01


# --------------------------------------------------------------------------
# cache
# --------------------------------------------------------------------------

def test_make_key_stable_and_varies():
    k1 = make_key("m1", "prompt A", 0.7)
    k2 = make_key("m1", "prompt A", 0.7)
    assert k1 == k2  # stable
    assert isinstance(k1, str) and len(k1) == 64  # sha256 hex

    assert make_key("m2", "prompt A", 0.7) != k1  # model differs
    assert make_key("m1", "prompt B", 0.7) != k1  # prompt differs
    assert make_key("m1", "prompt A", 0.0) != k1  # temperature differs


def test_response_cache_put_get_roundtrip_and_counters(tmp_path):
    path = tmp_path / "cache.sqlite"
    cache = ResponseCache(path)
    key = make_key("m1", "hello", 0.0)

    # miss on empty
    assert cache.get(key) is None
    assert cache.misses == 1
    assert cache.hits == 0

    value = {"text": "hi", "tokens": {"in": 3, "out": 5}, "nested": [1, 2, 3]}
    cache.put(key, value)
    assert key in cache

    got = cache.get(key)
    assert got == value
    assert cache.hits == 1
    assert cache.misses == 1

    # another hit
    cache.get(key)
    assert cache.hits == 2
    cache.close()


def test_response_cache_missing_key_returns_none(tmp_path):
    cache = ResponseCache(tmp_path / "c.sqlite")
    assert cache.get("does-not-exist") is None
    assert "does-not-exist" not in cache
    assert cache.misses == 1
    cache.close()


def test_response_cache_persists_across_reopen(tmp_path):
    path = tmp_path / "persist.sqlite"
    value = {"answer": 42}

    c1 = ResponseCache(path)
    c1.store("model-x", "the prompt", 0.5, value)
    c1.close()

    c2 = ResponseCache(path)
    got = c2.get_or_none("model-x", "the prompt", 0.5)
    assert got == value
    assert c2.hits == 1
    # different params -> miss
    assert c2.get_or_none("model-x", "the prompt", 0.9) is None
    assert c2.misses == 1
    c2.close()


def test_response_cache_convenience_helpers(tmp_path):
    cache = ResponseCache(tmp_path / "conv.sqlite")
    assert cache.get_or_none("m", "p", 0.1) is None
    cache.store("m", "p", 0.1, {"v": 1})
    assert cache.get_or_none("m", "p", 0.1) == {"v": 1}
    cache.close()


# --------------------------------------------------------------------------
# cost
# --------------------------------------------------------------------------

INJECTED_PRICES = {
    "cheap": {"input": 0.001, "output": 0.002},
    "pricey": {"input": 0.01, "output": 0.03},
    "unknown": {"input": 0.0, "output": 0.0},
}


def test_cost_tracker_accumulates():
    t = CostTracker(prices=INJECTED_PRICES)
    # 1000 in @ 0.001/1k = 0.001 ; 2000 out @ 0.002/1k = 0.004 => 0.005
    c1 = t.add("cheap", 1000, 2000)
    assert c1 == pytest.approx(0.005)
    assert t.total_usd == pytest.approx(0.005)

    # 1000 in @ 0.01 = 0.01 ; 1000 out @ 0.03 = 0.03 => 0.04
    c2 = t.add("pricey", 1000, 1000)
    assert c2 == pytest.approx(0.04)
    assert t.total_usd == pytest.approx(0.045)

    assert t.total_input_tokens == 2000
    assert t.total_output_tokens == 3000
    assert t.by_model["cheap"]["usd"] == pytest.approx(0.005)
    assert t.by_model["cheap"]["calls"] == 1
    assert t.by_model["pricey"]["input_tokens"] == 1000


def test_cost_tracker_budget_exceeded_not_recorded():
    t = CostTracker(budget_usd=0.01, prices=INJECTED_PRICES)
    # first call: 0.005, under budget
    t.add("cheap", 1000, 2000)
    assert t.total_usd == pytest.approx(0.005)

    # next call would be 0.04 -> total 0.045 > 0.01 : must raise and NOT record
    with pytest.raises(BudgetExceeded):
        t.add("pricey", 1000, 1000)

    assert t.total_usd == pytest.approx(0.005)  # unchanged
    assert "pricey" not in t.by_model
    assert t.total_input_tokens == 1000
    assert t.total_output_tokens == 2000


def test_cost_tracker_remaining_and_summary():
    t = CostTracker(budget_usd=1.0, prices=INJECTED_PRICES)
    t.add("cheap", 1000, 2000)  # 0.005
    assert t.remaining() == pytest.approx(0.995)

    s = t.summary()
    assert s["total_usd"] == pytest.approx(0.005)
    assert s["budget_usd"] == 1.0
    assert s["remaining"] == pytest.approx(0.995)
    assert s["total_input_tokens"] == 1000
    assert s["total_output_tokens"] == 2000
    assert "cheap" in s["by_model"]


def test_cost_tracker_no_budget_remaining_none():
    t = CostTracker(prices=INJECTED_PRICES)
    assert t.remaining() is None
    assert t.summary()["remaining"] is None


def test_cost_tracker_unknown_model_warns_zero_cost():
    t = CostTracker(prices=INJECTED_PRICES)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cost = t.add("mystery-model", 5000, 5000)
    assert cost == 0.0
    assert any("mystery-model" in str(w.message) for w in caught)


def test_default_prices_table_shape():
    assert "unknown" in PRICES
    for entry in PRICES.values():
        assert "input" in entry and "output" in entry
