"""Phase 5 tests: Google Gemini adapter, schema sanitizer, thoughtSignature & missing call ID."""

from __future__ import annotations

from harness.providers.compat import resolve_compat
from harness.providers.protocols.google_gemini import (
    GoogleGeminiAdapter,
    retain_thought_signature,
    sanitize_gemini_schema,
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


def _gemini_route_and_model(model_id: str = "gemini-2.5-pro") -> tuple[ProviderRoute, ModelSpec]:
    route = ProviderRoute(
        name="google",
        protocol="google-gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        auth_scheme="query_param",
    )
    model = ModelSpec(
        id=model_id,
        provider="google",
        context_window=1048576,
        max_output_tokens=65536,
        capabilities=ModelCapabilities(vision=True, tools=True, reasoning=True, reasoning_mode="budget"),
    )
    return route, model


def test_retain_thought_signature_never_overwrites_with_none() -> None:
    assert retain_thought_signature(None, "sig1") == "sig1"
    assert retain_thought_signature("sig1", None) == "sig1"
    assert retain_thought_signature("sig1", "") == "sig1"
    assert retain_thought_signature("sig1", "sig2") == "sig2"


def test_sanitize_gemini_schema_removes_unsupported_keywords() -> None:
    raw = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "mode": {"const": "fast", "default": "fast"},
            "tag": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        },
    }
    clean = sanitize_gemini_schema(raw)
    assert "$schema" not in clean
    assert "additionalProperties" not in clean
    assert clean["properties"]["mode"] == {"enum": ["fast"]}
    assert clean["properties"]["tag"] == {"type": "string", "nullable": True}


def test_gemini_outbound_error_image_placement_25_vs_3() -> None:
    adapter = GoogleGeminiAdapter()
    route, model_25 = _gemini_route_and_model("gemini-2.5-pro")
    _, model_3 = _gemini_route_and_model("gemini-3-pro")

    ctx = Context(
        system_prompt="System prompt",
        messages=[
            UserMessage(content="Check"),
            AssistantMessage(
                api="google-gemini",
                provider="google",
                model="gemini-2.5-pro",
                content=[
                    ThinkingBlock(thinking="hmm", signature="sig_t"),
                    ToolCallBlock(
                        id="c1",
                        name="snap",
                        arguments={},
                        provider_data={"google": {"thoughtSignature": "sig_fc"}},
                    ),
                ],
                stop_reason="toolUse",
            ),
            ToolResultMessage(
                tool_call_id="c1",
                tool_name="snap",
                is_error=True,
                content=[TextBlock(text="err"), ImageBlock(data="AAA", mime_type="image/png")],
            ),
        ],
        tools=[ToolDefinition(name="snap", description="d", parameters={"type": "object", "additionalProperties": False})],
    )

    compat_25 = resolve_compat(route, model_25, adapter.protocol_defaults())
    url, _, body_25 = adapter.build_request(
        ctx, ctx.messages, route, model_25, compat_25, RequestOptions(api_key="gem-key", thinking_budget=1024)
    )
    assert "key=gem-key" in url
    assert body_25["systemInstruction"] == {"parts": [{"text": "System prompt"}]}
    assert "additionalProperties" not in body_25["tools"][0]["functionDeclarations"][0]["parameters"]
    # Gemini 2.5 puts tool images in trailing user turn
    assert body_25["contents"][-1]["parts"][1]["inlineData"]["data"] == "AAA"

    compat_3 = resolve_compat(route, model_3, adapter.protocol_defaults())
    _, _, body_3 = adapter.build_request(
        ctx, ctx.messages, route, model_3, compat_3, RequestOptions(api_key="gem-key")
    )
    # Gemini 3+ keeps images inside functionResponse.parts
    assert "parts" in body_3["contents"][-1]["parts"][0]["functionResponse"]


async def test_gemini_sse_synthesizes_missing_call_id_and_retains_thought_sig() -> None:
    adapter = GoogleGeminiAdapter()
    route, model = _gemini_route_and_model()
    compat = resolve_compat(route, model, adapter.protocol_defaults())
    raw = load_sse_fixture("gemini_thought_sig_no_id.sse")

    events = [
        ev async for ev in adapter.decode_stream(replay_sse_fixture(raw, chunk_size=7), model, compat)
    ]
    done = events[-1]
    assert done.type == "done"
    assert done.reason == "toolUse"
    msg = done.message
    assert msg.response_id == "gem_resp_1"
    # Thinking signature retained from first part across second thinking delta without sig
    assert msg.content[0].type == "thinking"
    assert msg.content[0].thinking == "Plan step 1 and 2"
    assert msg.content[0].signature == "sig_part_1"
    assert msg.content[1].type == "text"
    assert msg.content[1].text == "Working on it."
    # Deterministic ID synthesized when functionCall.id absent + thoughtSignature preserved
    tc = msg.content[2]
    assert tc.type == "toolCall"
    assert tc.id == "gemini_call_1"
    assert tc.name == "search_code"
    assert tc.arguments == {"q": "TODO"}
    assert tc.provider_data == {"google": {"thoughtSignature": "sig_fc_1"}}
    assert msg.usage.input_tokens == 90
    assert msg.usage.cache_read == 25
    assert msg.usage.non_cached_input == 65
    assert msg.usage.reasoning_tokens == 12
    assert msg.usage.output_tokens == 32
