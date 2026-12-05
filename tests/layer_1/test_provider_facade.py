"""Phase 4 & 6 facade tests: HttpModelProvider error mapping, cancel/aclose, and cross-model flow."""

from __future__ import annotations

import asyncio

import httpx
import pytest
import respx

from harness.providers.provider import HttpModelProvider, classify_http_error
from harness.providers.sanitizer import sanitize_history_for_target
from harness.providers.transport import HttpStreamExecutor
from harness.schemas.config import (
    ModelCapabilities,
    ModelSpec,
    ProviderRoute,
    RequestOptions,
    TimeoutConfig,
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
from harness.schemas.ports import ModelProvider
from tests.layer_1.helpers import load_sse_fixture


def _route_and_model() -> tuple[ProviderRoute, ModelSpec]:
    route = ProviderRoute(
        name="openai",
        protocol="openai-completions",
        base_url="https://api.openai.com/v1",
        timeouts=TimeoutConfig(connect_s=2.0, chunk_idle_s=2.0, total_s=5.0),
    )
    model = ModelSpec(
        id="gpt-4o",
        provider="openai",
        context_window=128000,
        max_output_tokens=4096,
        capabilities=ModelCapabilities(vision=True, tools=True),
    )
    return route, model


def test_http_model_provider_implements_model_provider_protocol() -> None:
    provider = HttpModelProvider()
    assert isinstance(provider, ModelProvider)


def test_classify_http_error_negative_guard_for_throttling() -> None:
    # 400 containing throttling text must map to rate_limit, not context_overflow
    err_throttle = classify_http_error(400, "Rate limit exceeded; too many requests, max_tokens throttled")
    assert err_throttle.category == "rate_limit"
    assert err_throttle.retryable is True

    err_ctx = classify_http_error(400, "This model's maximum context length is 128000 tokens (context_length_exceeded)")
    assert err_ctx.category == "context_overflow"
    assert err_ctx.retryable is False

    err_429 = classify_http_error(429, "Too many requests", headers={"Retry-After": "2.5"})
    assert err_429.category == "rate_limit"
    assert err_429.retryable is True
    assert err_429.retry_after_ms == 2500

    err_401 = classify_http_error(401, "Invalid API key")
    assert err_401.category == "authentication"
    assert err_401.retryable is False


async def test_provider_complete_success_via_respx() -> None:
    raw = load_sse_fixture("openai_chat_parallel_tools.sse")
    with respx.mock(assert_all_called=True) as mock:
        mock.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                content=raw,
                headers={"content-type": "text/event-stream"},
            )
        )
        provider = HttpModelProvider()
        try:
            route, model = _route_and_model()
            msg = await provider.complete(
                Context(messages=[UserMessage(content="Hi")]),
                route,
                model,
                RequestOptions(api_key="sk-test"),
            )
            assert msg.stop_reason == "toolUse"
            assert msg.content[0].text == "Checking files 🚀"
            assert len([b for b in msg.content if b.type == "toolCall"]) == 2
        finally:
            await provider.aclose()


@pytest.mark.parametrize(
    ("status", "body", "expected_cat"),
    [
        (401, "Unauthorized", "authentication"),
        (429, "Rate limit", "rate_limit"),
        (400, "context_length_exceeded", "context_overflow"),
    ],
)
async def test_provider_maps_http_errors_to_ai_error_info(
    status: int, body: str, expected_cat: str
) -> None:
    with respx.mock(assert_all_called=True) as mock:
        mock.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(status, text=body)
        )
        provider = HttpModelProvider()
        try:
            route, model = _route_and_model()
            events = [
                ev
                async for ev in provider.stream(
                    Context(messages=[UserMessage(content="Hi")]),
                    route,
                    model,
                    RequestOptions(api_key="sk-test"),
                )
            ]
            assert events[-1].type == "error"
            assert events[-1].error.category == expected_cat
            assert events[-1].error.status == status
        finally:
            await provider.aclose()


async def test_provider_cancel_event_aborts_and_closes_response_stream() -> None:
    closed_flag = False

    class SlowByteStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"id":"1","choices":[{"delta":{"content":"hi"}}]}\n\n'
            await asyncio.sleep(5.0)

        async def aclose(self) -> None:
            nonlocal closed_flag
            closed_flag = True

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=SlowByteStream())

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = HttpModelProvider(executor=HttpStreamExecutor(client=client))
    route, model = _route_and_model()
    cancel = asyncio.Event()

    async def cancel_soon() -> None:
        await asyncio.sleep(0.05)
        cancel.set()

    task = asyncio.create_task(cancel_soon())
    try:
        events = [
            ev
            async for ev in provider.stream(
                Context(messages=[UserMessage(content="Hi")]),
                route,
                model,
                cancel_event=cancel,
            )
        ]
        assert events[-1].type == "error"
        assert events[-1].reason == "aborted"
        assert closed_flag is True
    finally:
        await task
        await client.aclose()


async def test_provider_timeout_maps_to_transport_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("idle timeout", request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = HttpModelProvider(executor=HttpStreamExecutor(client=client))
    route, model = _route_and_model()
    try:
        settled = await provider.complete(
            Context(messages=[UserMessage(content="Hi")]), route, model
        )
        assert settled.stop_reason == "error"
        assert "timeout" in (settled.error_message or "").lower()
    finally:
        await client.aclose()


def test_cross_model_claude_openai_gemini_claude_round_trip() -> None:
    claude_r = ProviderRoute(name="anthropic", protocol="anthropic-messages", base_url="https://api.anthropic.com/v1")
    claude_m = ModelSpec(id="claude-sonnet-4-20250514", provider="anthropic", context_window=200000, max_output_tokens=64000, capabilities=ModelCapabilities(vision=True, reasoning=True))
    openai_r = ProviderRoute(name="openai", protocol="openai-completions", base_url="https://api.openai.com/v1")
    openai_m = ModelSpec(id="gpt-4o", provider="openai", context_window=128000, max_output_tokens=4096, capabilities=ModelCapabilities(vision=True))
    gemini_r = ProviderRoute(name="google", protocol="google-gemini", base_url="https://generativelanguage.googleapis.com/v1beta")
    gemini_m = ModelSpec(id="gemini-2.5-pro", provider="google", context_window=1048576, max_output_tokens=65536, capabilities=ModelCapabilities(vision=True, reasoning=True))

    history = [
        UserMessage(content="Start"),
        AssistantMessage(
            api="anthropic-messages",
            provider="anthropic",
            model="claude-sonnet-4-20250514",
            content=[
                ThinkingBlock(thinking="claude thought", signature="sig_c"),
                ToolCallBlock(id="toolu_1", name="read", arguments={"p": "a"}),
            ],
            stop_reason="toolUse",
        ),
        ToolResultMessage(tool_call_id="toolu_1", tool_name="read", content=[TextBlock(text="ok")]),
    ]
    # Claude -> OpenAI
    h_openai = sanitize_history_for_target(history, openai_r, openai_m)
    assert all(b.type != "thinking" for b in h_openai[1].content)
    # Add OpenAI turn -> Gemini
    history.append(
        AssistantMessage(
            api="openai-completions",
            provider="openai",
            model="gpt-4o",
            content=[ToolCallBlock(id="call|oai", name="grep", arguments={"q": "x"})],
            stop_reason="toolUse",
        )
    )
    history.append(ToolResultMessage(tool_call_id="call|oai", tool_name="grep", content=[TextBlock(text="hit")]))
    h_gemini = sanitize_history_for_target(history, gemini_r, gemini_m)
    assert h_gemini[3].content[0].id == "call_oai"
    assert h_gemini[4].tool_call_id == "call_oai"

    # Add Gemini turn -> Claude
    history.append(
        AssistantMessage(
            api="google-gemini",
            provider="google",
            model="gemini-2.5-pro",
            content=[
                ThinkingBlock(thinking="gem thought", signature="sig_g", provider_data={"google": {"thoughtSignature": "sig_g"}}),
                TextBlock(text="Final"),
            ],
            stop_reason="stop",
        )
    )
    h_claude = sanitize_history_for_target(history, claude_r, claude_m)
    # Same-model Claude turn keeps its thinking block; foreign Gemini turn has thinking stripped
    assert any(b.type == "thinking" for b in h_claude[1].content)
    assert all(b.type != "thinking" for b in h_claude[5].content)


def test_bedrock_plugin_seam_registers_without_importing_boto3() -> None:
    provider = HttpModelProvider()
    assert provider.get_protocol("bedrock-converse") is None

    class DummyBedrockAdapter:
        id = "bedrock-converse"

        def protocol_defaults(self):
            return {}

        def build_request(self, context, sanitized_messages, route, model, compat, options):
            return ("https://bedrock.local", {}, {})

        async def decode_stream(self, byte_chunks, model, compat):
            if False:
                yield  # pragma: no cover

    provider.register_protocol("bedrock-converse", DummyBedrockAdapter())
    assert provider.get_protocol("bedrock-converse") is not None
