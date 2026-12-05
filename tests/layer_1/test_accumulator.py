"""Phase 3 tests: ToolCallAccumulator local quirks and strict JSON parse."""

from __future__ import annotations

from harness.providers.accumulator import ToolCallAccumulator


def test_ollama_reused_index_zero_parallel_calls() -> None:
    acc = ToolCallAccumulator()
    acc.feed({"index": 0, "id": "call_a", "function": {"name": "read", "arguments": '{"path":'}})
    acc.feed({"index": 0, "function": {"arguments": '"a.py"}'}})
    # Ollama reuses index=0 with new id & name after first JSON object closed
    acc.feed({"index": 0, "id": "call_b", "function": {"name": "list", "arguments": '{"dir":"."}'}})

    final = acc.finalize_all()
    assert len(final) == 2
    assert final[0].id == "call_a"
    assert final[0].name == "read"
    assert final[0].arguments == {"path": "a.py"}
    assert final[1].id == "call_b"
    assert final[1].name == "list"
    assert final[1].arguments == {"dir": "."}


def test_minimax_repeated_name_and_lmstudio_rotating_id() -> None:
    acc = ToolCallAccumulator()
    # MiniMax resends full name on every chunk; LM Studio rotates id mid-args without name
    acc.feed({"index": 0, "id": "id_1", "function": {"name": "search", "arguments": '{"q":'}})
    acc.feed({"index": 0, "id": "id_2", "function": {"arguments": '"hello'}})
    acc.feed({"index": 0, "function": {"name": "search", "arguments": '"}'}})

    final = acc.finalize_all()
    assert len(final) == 1
    assert final[0].id == "id_2"
    assert final[0].name == "search"
    assert final[0].arguments == {"q": "hello"}
    assert final[0].arguments_error is None


def test_malformed_json_sets_arguments_error_without_repair() -> None:
    acc = ToolCallAccumulator()
    acc.feed({"index": 0, "id": "call_bad", "function": {"name": "edit", "arguments": '{"path": "x.py", '}})

    final = acc.finalize_all()
    assert len(final) == 1
    assert final[0].arguments == {}
    assert final[0].arguments_error is not None
    assert "Received arguments:" in final[0].arguments_error
