"""Phase 4 M1 tests: OpenAI Chat Completions outbound lowering and recorded SSE decode."""

from __future__ import annotations

from harness.providers.compat import resolve_compat
from harness.providers.protocols.openai_completions import OpenAICompletionsAdapter
from harness.schemas.config import (
    CompatPatch,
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
    ToolCallBlock,
    ToolResultMessage,
    UserMessage,
)
from tests.layer_1.helpers import load_sse_fixture, replay_sse_fixture


def _openai_route_and_model() -> tuple[ProviderRoute, ModelSpec]:
    route = ProviderRoute(
        name="openai",
        protocol="openai-completions",
        base_url="https://api.openai.com/v1",
    )
    model = ModelSpec(
        id="gpt-4o",
        provider="openai",
        context_window=128000,
        max_output_tokens=4096,
        capabilities=ModelCapabilities(vision=True, tools=True, strict_tools=True),
    )
    return route, model


def test_openai_outbound_lowering_and_tool_image_trailing_user() -> None:
    adapter = OpenAICompletionsAdapter()
    route, model = _openai_route_and_model()
    compat = resolve_compat(route, model, adapter.protocol_defaults())

    ctx = Context(
        system_prompt="System instructions",
        messages=[
            UserMessage(content="Run tool"),
            AssistantMessage(
                api="openai-completions",
                provider="openai",
                model="gpt-4o",
                content=[ToolCallBlock(id="c1", name="snap", arguments={})],
                stop_reason="toolUse",
            ),
            ToolResultMessage(
                tool_call_id="c1",
                tool_name="snap",
                content=[
                    TextBlock(text="Captured"),
                    ImageBlock(data="BASE64", mime_type="image/png"),
                ],
            ),
        ],
        tools=[
            ToolDefinition(
                name="snap",
                description="Take screenshot",
                parameters={"type": "object", "properties": {}},
                strict=True,
            )
        ],
    )

    url, headers, body = adapter.build_request(
        ctx,
        ctx.messages,
        route,
        model,
        compat,
        RequestOptions(api_key="sk-test", prompt_cache_key="sess-1"),
    )
    assert url == "https://api.openai.com/v1/chat/completions"
    assert headers["Authorization"] == "Bearer sk-test"
    assert body["messages"][0]["role"] == "developer"
    assert body["messages"][-2]["role"] == "tool"
    assert body["messages"][-1]["role"] == "user"
    assert body["messages"][-1]["content"][1]["type"] == "image_url"
    assert body["tools"][0]["function"]["strict"] is True
    assert body["prompt_cache_key"] == "sess-1"


async def test_openai_parallel_calls_and_usage_from_sse_fixture() -> None:
    adapter = OpenAICompletionsAdapter()
    route, model = _openai_route_and_model()
    compat = resolve_compat(route, model, adapter.protocol_defaults())
    raw = load_sse_fixture("openai_chat_parallel_tools.sse")

    events = [
        ev async for ev in adapter.decode_stream(replay_sse_fixture(raw, chunk_size=7), model, compat)
    ]
    done = events[-1]
    assert done.type == "done"
    assert done.reason == "toolUse"
    assert done.message.content[0].type == "text"
    assert done.message.content[0].text == "Checking files 🚀"
    assert done.message.content[1].type == "toolCall"
    assert done.message.content[1].name == "read_file"
    assert done.message.content[1].arguments == {"path": "a.py"}
    assert done.message.content[2].type == "toolCall"
    assert done.message.content[2].name == "list_dir"
    assert done.message.content[2].arguments == {"dir": "."}
    assert done.message.usage.input_tokens == 120
    assert done.message.usage.cache_read == 40
    assert done.message.usage.non_cached_input == 80
    assert done.message.usage.reasoning_tokens == 10


async def test_openai_truncated_eof_emits_error_never_stop() -> None:
    adapter = OpenAICompletionsAdapter()
    route, model = _openai_route_and_model()
    compat = resolve_compat(route, model, adapter.protocol_defaults())
    raw = load_sse_fixture("openai_chat_truncated_eof.sse")

    events = [
        ev async for ev in adapter.decode_stream(replay_sse_fixture(raw, chunk_size=5), model, compat)
    ]
    last = events[-1]
    assert last.type == "error"
    assert last.error.category == "transport"
    assert "finish_reason" in last.error.message


async def test_openai_malformed_args_populates_arguments_error() -> None:
    adapter = OpenAICompletionsAdapter()
    route, model = _openai_route_and_model()
    compat = resolve_compat(route, model, adapter.protocol_defaults())
    raw = load_sse_fixture("openai_chat_malformed_args.sse")

    events = [
        ev async for ev in adapter.decode_stream(replay_sse_fixture(raw, chunk_size=7), model, compat)
    ]
    done = events[-1]
    assert done.type == "done"
    tc = done.message.content[0]
    assert tc.type == "toolCall"
    assert tc.arguments == {}
    assert tc.arguments_error is not None


async def test_openai_router_shim_triggers_error_event() -> None:
    adapter = OpenAICompletionsAdapter()
    route = ProviderRoute(
        name="custom",
        protocol="openai-completions",
        base_url="https://proxy.example.com/v1",
        default_compat=CompatPatch(require_finish_reason=True),
    )
    model = ModelSpec(id="m", provider="custom", context_window=8192, max_output_tokens=1024)
    compat = resolve_compat(route, model, adapter.protocol_defaults())
    raw = load_sse_fixture("openai_chat_router_shim.sse")

    events = [
        ev async for ev in adapter.decode_stream(replay_sse_fixture(raw, chunk_size=3), model, compat)
    ]
    last = events[-1]
    assert last.type == "error"
    assert last.error.category == "transport"
    assert "timeout shim" in last.error.message
