"""Phase 2 exit gate tests: canonical schemas, Usage invariants, CompatPatch, zero-I/O check."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from pydantic import TypeAdapter, ValidationError

from harness.schemas.config import CompatPatch
from harness.schemas.messages import (
    AIErrorInfo,
    AssistantMessage,
    AssistantMessageEvent,
    Message,
    StreamDoneEvent,
    StreamErrorEvent,
    StreamStartEvent,
    SystemMessage,
    TextBlock,
    TextDeltaEvent,
    ThinkingBlock,
    ToolCallBlock,
    ToolResultMessage,
    Usage,
    UserMessage,
)


def test_message_discriminated_union_round_trip() -> None:
    adapter = TypeAdapter(list[Message])
    msgs: list[Message] = [
        SystemMessage(content="You are helpful."),
        UserMessage(content="Hello"),
        AssistantMessage(
            api="openai-completions",
            provider="openai",
            model="gpt-4o",
            content=[
                ThinkingBlock(thinking="Hmm", signature="sig1"),
                TextBlock(text="Calling tool"),
                ToolCallBlock(id="call_1", name="read_file", arguments={"path": "a.py"}),
            ],
            usage=Usage(non_cached_input=50, cache_read=20, output_tokens=15),
            stop_reason="toolUse",
        ),
        ToolResultMessage(
            tool_call_id="call_1",
            tool_name="read_file",
            content=[TextBlock(text="print('hi')")],
            details={"bytes": 11},
        ),
    ]
    raw_json = adapter.dump_json(msgs)
    restored = adapter.validate_json(raw_json)
    assert restored == msgs


def test_assistant_message_event_round_trip() -> None:
    adapter = TypeAdapter(list[AssistantMessageEvent])
    msg = AssistantMessage(
        api="anthropic-messages",
        provider="anthropic",
        model="claude-sonnet-4-20250514",
        content=[TextBlock(text="Done")],
        stop_reason="stop",
    )
    events: list[AssistantMessageEvent] = [
        StreamStartEvent(),
        TextDeltaEvent(content_index=0, delta="Done"),
        StreamDoneEvent(reason="stop", message=msg),
        StreamErrorEvent(
            reason="error",
            error=AIErrorInfo(category="rate_limit", message="429", status=429, retryable=True),
        ),
    ]
    raw_json = adapter.dump_json(events)
    assert adapter.validate_json(raw_json) == events


def test_usage_invariants_fill_without_double_counting() -> None:
    # Case 1: component breakdown provided -> input_tokens and total_tokens filled
    u1 = Usage(non_cached_input=60, cache_read=30, cache_write=10, output_tokens=25)
    assert u1.input_tokens == 100
    assert u1.total_tokens == 125

    # Case 2: inclusive input_tokens provided (OpenAI/Gemini style) -> non_cached_input derived
    u2 = Usage(input_tokens=120, cache_read=40, output_tokens=30)
    assert u2.non_cached_input == 80
    assert u2.total_tokens == 150

    # Case 3: inconsistent totals rejected
    with pytest.raises(ValidationError):
        Usage(non_cached_input=50, cache_read=20, input_tokens=999)


def test_compat_patch_preserves_explicit_false_and_omits_none() -> None:
    patch = CompatPatch(supports_store=False, supports_developer_role=True, custom_flag="x")
    dumped = patch.model_dump(exclude_none=True)
    assert dumped == {
        "supports_store": False,
        "supports_developer_role": True,
        "custom_flag": "x",
    }
    assert "max_tokens_field" not in dumped


def test_schemas_has_zero_io_or_provider_imports() -> None:
    schemas_dir = Path(__file__).resolve().parents[2] / "harness" / "schemas"
    forbidden_roots = {"httpx", "sqlite3", "docker", "os", "subprocess"}
    for py_file in schemas_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in forbidden_roots
                    assert not alias.name.startswith("harness.providers")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in forbidden_roots
                assert not node.module.startswith("harness.providers")
                assert not node.module.startswith("harness.tools")
                assert not node.module.startswith("harness.sandbox")
