"""Phase 5 tests: OpenAI Responses API outbound lowering and item-based SSE decoding."""

from __future__ import annotations

from harness.providers.compat import resolve_compat
from harness.providers.protocols.openai_responses import OpenAIResponsesAdapter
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
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    ToolResultMessage,
    UserMessage,
)
from tests.layer_1.helpers import load_sse_fixture, replay_sse_fixture


def _responses_route_and_model() -> tuple[ProviderRoute, ModelSpec]:
    route = ProviderRoute(
        name="openai",
        protocol="openai-responses",
        base_url="https://api.openai.com/v1",
    )
    model = ModelSpec(
        id="o3",
        provider="openai",
        context_window=200000,
        max_output_tokens=32768,
        capabilities=ModelCapabilities(vision=True, tools=True, strict_tools=True, reasoning=True, reasoning_mode="effort"),
    )
    return route, model


def test_openai_responses_outbound_lowering() -> None:
    adapter = OpenAIResponsesAdapter()
    route, model = _responses_route_and_model()
    compat = resolve_compat(route, model, adapter.protocol_defaults())

    ctx = Context(
        system_prompt="Be concise.",
        messages=[
            UserMessage(content="Run ls"),
            AssistantMessage(
                api="openai-responses",
                provider="openai",
                model="o3",
                content=[
                    ThinkingBlock(
                        thinking="Plan",
                        signature="enc_xyz",
                        provider_data={"openai": {"item_id": "rs_1", "encrypted_content": "enc_xyz"}},
                    ),
                    TextBlock(text="Running", provider_data={"openai": {"item_id": "msg_1"}}),
                    ToolCallBlock(
                        id="call_resp_1",
                        name="run_cmd",
                        arguments={"cmd": "ls"},
                        provider_data={"openai": {"item_id": "fc_1"}},
                    ),
                ],
                stop_reason="toolUse",
            ),
            ToolResultMessage(
                tool_call_id="call_resp_1",
                tool_name="run_cmd",
                content=[TextBlock(text="file.txt")],
            ),
        ],
        tools=[ToolDefinition(name="run_cmd", description="run", parameters={"type": "object"}, strict=True)],
    )

    url, headers, body = adapter.build_request(
        ctx, ctx.messages, route, model, compat, RequestOptions(api_key="sk-test", reasoning_effort="high")
    )
    assert url == "https://api.openai.com/v1/responses"
    assert headers["Authorization"] == "Bearer sk-test"
    assert body["instructions"] == "Be concise."
    assert body["reasoning"] == {"effort": "high"}
    assert body["input"][1]["type"] == "reasoning"
    assert body["input"][1]["encrypted_content"] == "enc_xyz"
    assert body["input"][3]["type"] == "function_call"
    assert body["input"][4]["type"] == "function_call_output"


async def test_openai_responses_sse_items_and_provider_data() -> None:
    adapter = OpenAIResponsesAdapter()
    route, model = _responses_route_and_model()
    compat = resolve_compat(route, model, adapter.protocol_defaults())
    raw = load_sse_fixture("openai_responses_items.sse")

    events = [
        ev async for ev in adapter.decode_stream(replay_sse_fixture(raw, chunk_size=7), model, compat)
    ]
    done = events[-1]
    assert done.type == "done"
    assert done.reason == "toolUse"
    msg = done.message
    assert msg.response_id == "resp_1"
    assert msg.content[0].type == "thinking"
    assert msg.content[0].provider_data == {"openai": {"item_id": "rs_1", "encrypted_content": "enc_xyz"}}
    assert msg.content[1].type == "text"
    assert msg.content[1].text == "Calling tool."
    assert msg.content[2].type == "toolCall"
    assert msg.content[2].id == "call_resp_1"
    assert msg.content[2].arguments == {"cmd": "ls"}
    assert msg.usage.non_cached_input == 70
    assert msg.usage.cache_read == 30
    assert msg.usage.reasoning_tokens == 15
