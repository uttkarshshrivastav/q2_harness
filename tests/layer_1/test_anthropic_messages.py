"""Phase 5 tests: Anthropic Messages outbound lowering and SSE stream decoding."""

from __future__ import annotations

from harness.providers.compat import resolve_compat
from harness.providers.protocols.anthropic_messages import (
    AnthropicMessagesAdapter,
    merge_anthropic_usage,
)
from harness.schemas.config import (
    ModelCapabilities,
    ModelSpec,
    ProviderRoute,
    RequestOptions,
    ToolDefinition,
)
from harness.schemas.messages import (
    AssistantMessage,
    Context,
    ImageBlock,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    ToolResultMessage,
    UserMessage,
)
from tests.layer_1.helpers import load_sse_fixture, replay_sse_fixture


def _anthropic_route_and_model() -> tuple[ProviderRoute, ModelSpec]:
    route = ProviderRoute(
        name="anthropic",
        protocol="anthropic-messages",
        base_url="https://api.anthropic.com/v1",
        auth_scheme="x-api-key",
    )
    model = ModelSpec(
        id="claude-sonnet-4-20250514",
        provider="anthropic",
        context_window=200000,
        max_output_tokens=64000,
        capabilities=ModelCapabilities(vision=True, tools=True, reasoning=True, reasoning_mode="budget"),
    )
    return route, model


def test_merge_anthropic_usage_preserves_message_start_on_null() -> None:
    start = {"non_cached_input": 80, "cache_read": 20, "cache_write": 10, "output_tokens": 1}
    assert merge_anthropic_usage(start, None) == start
    updated = merge_anthropic_usage(start, {"output_tokens": 25})
    assert updated["non_cached_input"] == 80
    assert updated["cache_read"] == 20
    assert updated["output_tokens"] == 25


def test_anthropic_outbound_system_grouping_and_error_image_stripping() -> None:
    adapter = AnthropicMessagesAdapter()
    route, model = _anthropic_route_and_model()
    compat = resolve_compat(route, model, adapter.protocol_defaults())

    ctx = Context(
        system_prompt="Top system",
        messages=[
            UserMessage(content="Go"),
            AssistantMessage(
                api="anthropic-messages",
                provider="anthropic",
                model="claude-sonnet-4-20250514",
                content=[
                    ThinkingBlock(thinking="Think", signature="sig_a"),
                    ThinkingBlock(thinking="", redacted=True, provider_data={"anthropic": {"data": "ENC"}}),
                    ToolCallBlock(id="t1", name="fn1", arguments={}),
                    ToolCallBlock(id="t2", name="fn2", arguments={}),
                ],
                stop_reason="toolUse",
            ),
            ToolResultMessage(
                tool_call_id="t1",
                tool_name="fn1",
                is_error=True,
                content=[
                    TextBlock(text="failed"),
                    ImageBlock(data="IMG1", mime_type="image/png"),
                ],
            ),
            ToolResultMessage(
                tool_call_id="t2",
                tool_name="fn2",
                is_error=False,
                content=[TextBlock(text="ok")],
            ),
        ],
        tools=[ToolDefinition(name="fn1", description="d", parameters={"type": "object"})],
    )

    url, headers, body = adapter.build_request(
        ctx, ctx.messages, route, model, compat, RequestOptions(api_key="ant-key", thinking_budget=2048)
    )
    assert url == "https://api.anthropic.com/v1/messages"
    assert headers["x-api-key"] == "ant-key"
    assert body["system"] == "Top system"
    assert all(m["role"] != "system" for m in body["messages"])
    assert body["thinking"] == {"type": "enabled", "budget_tokens": 2048}

    # Assistant preserves thinking -> redacted_thinking -> tool_use order
    asst_content = body["messages"][1]["content"]
    assert [b["type"] for b in asst_content] == [
        "thinking",
        "redacted_thinking",
        "tool_use",
        "tool_use",
    ]
    assert asst_content[1]["data"] == "ENC"

    # Consecutive ToolResultMessages grouped into one user turn; error image moved out of tool_result
    tool_user_turn = body["messages"][2]
    assert tool_user_turn["role"] == "user"
    assert tool_user_turn["content"][0]["type"] == "tool_result"
    assert all(p["type"] != "image" for p in tool_user_turn["content"][0]["content"])
    assert tool_user_turn["content"][1]["type"] == "tool_result"
    assert tool_user_turn["content"][2]["type"] == "image"


async def test_anthropic_sse_thinking_signature_and_null_usage() -> None:
    adapter = AnthropicMessagesAdapter()
    route, model = _anthropic_route_and_model()
    compat = resolve_compat(route, model, adapter.protocol_defaults())
    raw = load_sse_fixture("anthropic_thinking_null_usage.sse")

    events = [
        ev async for ev in adapter.decode_stream(replay_sse_fixture(raw, chunk_size=7), model, compat)
    ]
    done = events[-1]
    assert done.type == "done"
    assert done.reason == "toolUse"
    msg = done.message
    assert msg.response_id == "msg_ant_1"
    assert msg.content[0].type == "thinking"
    assert msg.content[0].thinking == "Step 1: check."
    assert msg.content[0].signature == "sig_abc123"
    assert msg.content[1].type == "text"
    assert msg.content[1].text == "Let me check."
    assert msg.content[2].type == "toolCall"
    assert msg.content[2].arguments == {"path": "README.md"}
    # Preserved from message_start despite message_delta usage: null
    assert msg.usage.non_cached_input == 80
    assert msg.usage.cache_read == 20
    assert msg.usage.cache_write == 10
    assert msg.usage.input_tokens == 110
