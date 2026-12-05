"""Phase 4 tests: 4-tier compat resolution and cross-model history sanitizer."""

from __future__ import annotations

from harness.providers.compat import resolve_compat
from harness.providers.sanitizer import sanitize_history_for_target
from harness.schemas.config import (
    CompatPatch,
    ModelCapabilities,
    ModelSpec,
    ProviderRoute,
)
from harness.schemas.messages import (
    AssistantMessage,
    ImageBlock,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    ToolResultMessage,
    UserMessage,
)


def test_resolve_compat_four_tier_precedence() -> None:
    route = ProviderRoute(
        name="openai",
        protocol="openai-completions",
        base_url="https://api.openai.com/v1",
        default_compat=CompatPatch(supports_store=False),
    )
    model = ModelSpec(
        id="o3-mini",
        provider="openai",
        context_window=200000,
        max_output_tokens=16384,
        compat=CompatPatch(supports_developer_role=False, custom_flag="override"),
    )
    resolved = resolve_compat(route, model, protocol_defaults={"require_finish_reason": True})
    assert resolved.supports_store is False  # route overrode host auto-detect True
    assert resolved.supports_developer_role is False  # model overrode host auto-detect True
    assert resolved.supports_strict_tools is True  # inherited from host auto-detect
    assert resolved.require_finish_reason is True  # inherited from protocol defaults
    assert resolved.extra["custom_flag"] == "override"


def test_sanitize_history_cross_model_round_trip_and_orphans() -> None:
    claude_route = ProviderRoute(
        name="anthropic", protocol="anthropic-messages", base_url="https://api.anthropic.com/v1"
    )
    claude_model = ModelSpec(
        id="claude-sonnet-4-20250514",
        provider="anthropic",
        context_window=200000,
        max_output_tokens=64000,
        capabilities=ModelCapabilities(vision=True, reasoning=True),
    )
    non_vision_openai_route = ProviderRoute(
        name="openai", protocol="openai-completions", base_url="https://api.openai.com/v1"
    )
    non_vision_openai_model = ModelSpec(
        id="gpt-text-only",
        provider="openai",
        context_window=128000,
        max_output_tokens=4096,
        capabilities=ModelCapabilities(vision=False, reasoning=False),
    )

    history = [
        UserMessage(
            content=[
                TextBlock(text="Look at this"),
                ImageBlock(data="AAAA", mime_type="image/png"),
            ]
        ),
        AssistantMessage(
            api="anthropic-messages",
            provider="anthropic",
            model="claude-sonnet-4-20250514",
            stop_reason="toolUse",
            content=[
                ThinkingBlock(
                    thinking="Secret thought",
                    signature="sig_1",
                    provider_data={"anthropic": {"sig": "1"}},
                ),
                TextBlock(text="Calling tool", provider_data={"anthropic": {"t": 1}}),
                ToolCallBlock(
                    id="call|pipe:1",
                    name="read_file",
                    arguments={"path": "a.py"},
                    provider_data={"anthropic": {"x": 2}},
                ),
                ToolCallBlock(id="call_orphan", name="list_dir", arguments={}),
            ],
        ),
        ToolResultMessage(
            tool_call_id="call|pipe:1",
            tool_name="read_file",
            content=[
                TextBlock(text="ok"),
                ImageBlock(data="BBBB", mime_type="image/png"),
            ],
        ),
        # Errored assistant turn must be dropped
        AssistantMessage(
            api="anthropic-messages",
            provider="anthropic",
            model="claude-sonnet-4-20250514",
            stop_reason="error",
            error_message="boom",
            content=[TextBlock(text="partial garbage")],
        ),
    ]

    # 1. Cross-model switch: Claude -> non-vision OpenAI
    for_openai = sanitize_history_for_target(
        history, non_vision_openai_route, non_vision_openai_model
    )
    # Expect: user, assistant, toolResult(call_pipe_1), synthetic toolResult(call_orphan)
    assert len(for_openai) == 4
    assert isinstance(for_openai[0].content, list)
    assert for_openai[0].content[1].type == "text"
    assert "omitted" in for_openai[0].content[1].text

    asst = for_openai[1]
    assert asst.role == "assistant"
    # Foreign ThinkingBlock dropped & provider_data stripped
    assert all(b.type != "thinking" for b in asst.content)
    assert all(b.provider_data is None for b in asst.content)
    remapped_tc = asst.content[1]
    assert remapped_tc.id == "call_pipe_1"

    tr1 = for_openai[2]
    assert tr1.role == "toolResult"
    assert tr1.tool_call_id == "call_pipe_1"
    assert tr1.content[1].type == "text"

    tr_orphan = for_openai[3]
    assert tr_orphan.role == "toolResult"
    assert tr_orphan.tool_call_id == "call_orphan"
    assert tr_orphan.is_error is True

    # 2. Same-model replay back to Claude preserves ThinkingBlock & provider_data
    for_claude = sanitize_history_for_target(history[:3], claude_route, claude_model)
    assert any(b.type == "thinking" for b in for_claude[1].content)
    assert for_claude[1].content[0].provider_data == {"anthropic": {"sig": "1"}}
