"""Anthropic Messages protocol adapter (/v1/messages)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from harness.providers.compat import ResolvedCompat
from harness.providers.protocols.base import apply_auth
from harness.providers.transport import (
    ProtocolParseError,
    RouterShimBuffer,
    RouterShimError,
    SseDecoder,
)
from harness.schemas.config import ModelSpec, ProviderRoute, RequestOptions
from harness.schemas.messages import (
    AIErrorInfo,
    AssistantContent,
    AssistantMessage,
    AssistantMessageEvent,
    Context,
    ImageBlock,
    Message,
    StreamDoneEvent,
    StreamErrorEvent,
    StreamStartEvent,
    TextBlock,
    TextDeltaEvent,
    TextEndEvent,
    TextStartEvent,
    ThinkingBlock,
    ThinkingDeltaEvent,
    ThinkingEndEvent,
    ThinkingStartEvent,
    ToolCallBlock,
    ToolCallDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
    ToolResultMessage,
    Usage,
)

_ANTHROPIC_API_VERSION = "2023-06-01"


def merge_anthropic_usage(
    current: dict[str, int], event_usage: dict[str, Any] | None
) -> dict[str, int]:
    """Preserve message_start input_tokens when proxies send usage: null or omit fields."""
    if not event_usage:
        return current
    merged = dict(current)
    for src, dst in (
        ("input_tokens", "non_cached_input"),
        ("output_tokens", "output_tokens"),
        ("cache_read_input_tokens", "cache_read"),
        ("cache_creation_input_tokens", "cache_write"),
    ):
        if event_usage.get(src) is not None:
            merged[dst] = int(event_usage[src])
    return merged


def _image_to_anthropic_block(img: ImageBlock) -> dict[str, Any]:
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": img.mime_type,
            "data": img.data,
        },
    }


def _convert_messages(
    system_prompt: str,
    messages: list[Message],
) -> tuple[str | None, list[dict[str, Any]]]:
    system_parts: list[str] = [system_prompt] if system_prompt else []
    wire: list[dict[str, Any]] = []

    i = 0
    n = len(messages)
    while i < n:
        msg = messages[i]
        if msg.role == "system":
            if msg.content:
                system_parts.append(msg.content)
            i += 1
        elif msg.role == "user":
            if isinstance(msg.content, str):
                wire.append({"role": "user", "content": msg.content})
            else:
                blocks = [
                    {"type": "text", "text": b.text}
                    if b.type == "text"
                    else _image_to_anthropic_block(b)
                    for b in msg.content
                ]
                wire.append({"role": "user", "content": blocks})
            i += 1
        elif msg.role == "assistant":
            blocks: list[dict[str, Any]] = []
            for block in msg.content:
                if block.type == "thinking":
                    if block.redacted:
                        redacted_data = ""
                        if block.provider_data:
                            for pdata in block.provider_data.values():
                                if "data" in pdata:
                                    redacted_data = str(pdata["data"])
                                    break
                        blocks.append({"type": "redacted_thinking", "data": redacted_data})
                    else:
                        tb: dict[str, Any] = {"type": "thinking", "thinking": block.thinking}
                        if block.signature:
                            tb["signature"] = block.signature
                        blocks.append(tb)
                elif block.type == "text":
                    blocks.append({"type": "text", "text": block.text})
                elif block.type == "toolCall":
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": block.id,
                            "name": block.name,
                            "input": block.arguments,
                        }
                    )
            wire.append({"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]})
            i += 1
        elif msg.role == "toolResult":
            # Group consecutive ToolResultMessage turns into one role="user" message.
            user_blocks: list[dict[str, Any]] = []
            trailing_error_images: list[dict[str, Any]] = []
            while i < n and messages[i].role == "toolResult":
                tr = messages[i]
                assert isinstance(tr, ToolResultMessage)
                inner: list[dict[str, Any]] = []
                for part in tr.content:
                    if part.type == "text":
                        inner.append({"type": "text", "text": part.text})
                    elif part.type == "image":
                        img_block = _image_to_anthropic_block(part)
                        if tr.is_error:
                            # Anthropic rejects images inside is_error=True tool_result blocks.
                            trailing_error_images.append(img_block)
                        else:
                            inner.append(img_block)
                if tr.is_error and not inner:
                    inner.append({"type": "text", "text": "(error image moved below)"})
                user_blocks.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tr.tool_call_id,
                        "content": inner if inner else "",
                        "is_error": tr.is_error,
                    }
                )
                i += 1
            user_blocks.extend(trailing_error_images)
            wire.append({"role": "user", "content": user_blocks})
        else:
            i += 1

    joined_system = "\n\n".join(system_parts) if system_parts else None
    return joined_system, wire


@dataclass
class _ActiveBlock:
    kind: str  # "text" | "thinking" | "redacted_thinking" | "tool_use"
    content_index: int
    text_parts: list[str] = field(default_factory=list)
    sig_parts: list[str] = field(default_factory=list)
    redacted_data: str = ""
    tool_id: str = ""
    tool_name: str = ""
    arg_parts: list[str] = field(default_factory=list)


class AnthropicMessagesAdapter:
    """Bidirectional adapter for Anthropic Messages API (/v1/messages)."""

    id = "anthropic-messages"

    def protocol_defaults(self) -> dict[str, Any]:
        return {
            "require_finish_reason": True,
            "supports_usage_in_streaming": True,
            "tool_schema_sanitizer": "anthropic",
        }

    def build_request(
        self,
        context: Context,
        sanitized_messages: list[Message],
        route: ProviderRoute,
        model: ModelSpec,
        compat: ResolvedCompat,
        options: RequestOptions,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        url = f"{route.base_url.rstrip('/')}/messages"
        url, headers = apply_auth(
            url,
            route,
            options,
            extra_headers={"anthropic-version": _ANTHROPIC_API_VERSION},
        )

        system_text, wire_messages = _convert_messages(
            context.system_prompt, sanitized_messages
        )
        body: dict[str, Any] = {
            "model": model.id,
            "messages": wire_messages,
            "max_tokens": options.max_output_tokens or model.max_output_tokens,
            "stream": True,
        }
        if system_text:
            body["system"] = system_text
        if options.temperature is not None:
            body["temperature"] = options.temperature
        if options.thinking_budget is not None and model.capabilities.reasoning:
            body["thinking"] = {
                "type": "enabled",
                "budget_tokens": options.thinking_budget,
            }
        if context.tools:
            body["tools"] = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters,
                }
                for t in context.tools
            ]
        if options.extra_body:
            body.update(options.extra_body)

        return url, headers, body

    async def decode_stream(
        self,
        byte_chunks: AsyncIterator[bytes],
        model: ModelSpec,
        compat: ResolvedCompat,
    ) -> AsyncIterator[AssistantMessageEvent]:
        decoder = SseDecoder()
        shim = RouterShimBuffer()

        response_id: str | None = None
        usage_map: dict[str, int] = {
            "non_cached_input": 0,
            "cache_read": 0,
            "cache_write": 0,
            "output_tokens": 0,
        }
        raw_stop_reason: str | None = None
        saw_message_stop = False

        active_blocks: dict[int, _ActiveBlock] = {}
        final_blocks: list[AssistantContent] = []
        has_tool_calls = False
        next_content_idx = 0

        partial = AssistantMessage(
            api=self.id,
            provider=model.provider,
            model=model.id,
            stop_reason="pending",
        )
        yield StreamStartEvent(partial=partial)

        def current_usage() -> Usage:
            return Usage(**usage_map)

        def parse_tool_block(blk: _ActiveBlock) -> ToolCallBlock:
            raw = "".join(blk.arg_parts).strip()
            if not raw:
                return ToolCallBlock(id=blk.tool_id, name=blk.tool_name, arguments={})
            try:
                parsed = json.loads(raw)
                if not isinstance(parsed, dict):
                    raise ValueError("Tool arguments must be a JSON object")
                return ToolCallBlock(id=blk.tool_id, name=blk.tool_name, arguments=parsed)
            except Exception as exc:
                return ToolCallBlock(
                    id=blk.tool_id,
                    name=blk.tool_name,
                    arguments={},
                    arguments_error=f"{exc}\n\nReceived arguments:\n{raw}",
                )

        def process_event(ev_name: str | None, raw_data: str) -> list[AssistantMessageEvent]:
            nonlocal response_id, usage_map, raw_stop_reason, saw_message_stop
            nonlocal has_tool_calls, next_content_idx
            out: list[AssistantMessageEvent] = []
            try:
                payload = json.loads(raw_data)
            except json.JSONDecodeError as exc:
                raise ProtocolParseError(f"Invalid JSON in Anthropic SSE frame: {exc}") from exc
            if not isinstance(payload, dict):
                raise ProtocolParseError("Anthropic SSE frame must be a JSON object")

            kind = payload.get("type") or ev_name
            if kind == "error":
                err = payload.get("error") or {}
                msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                raise ProtocolParseError(f"Anthropic stream error: {msg}")

            if kind == "message_start":
                msg_obj = payload.get("message") or {}
                if msg_obj.get("id"):
                    response_id = str(msg_obj["id"])
                usage_map = merge_anthropic_usage(usage_map, msg_obj.get("usage"))
            elif kind == "content_block_start":
                wire_idx = int(payload.get("index", 0))
                cb = payload.get("content_block") or {}
                cb_type = cb.get("type", "text")
                c_idx = next_content_idx
                next_content_idx += 1

                if cb_type == "text":
                    blk = _ActiveBlock(kind="text", content_index=c_idx)
                    if cb.get("text"):
                        blk.text_parts.append(str(cb["text"]))
                    active_blocks[wire_idx] = blk
                    out.append(TextStartEvent(content_index=c_idx))
                elif cb_type == "thinking":
                    blk = _ActiveBlock(kind="thinking", content_index=c_idx)
                    if cb.get("thinking"):
                        blk.text_parts.append(str(cb["thinking"]))
                    if cb.get("signature"):
                        blk.sig_parts.append(str(cb["signature"]))
                    active_blocks[wire_idx] = blk
                    out.append(ThinkingStartEvent(content_index=c_idx))
                elif cb_type == "redacted_thinking":
                    blk = _ActiveBlock(
                        kind="redacted_thinking",
                        content_index=c_idx,
                        redacted_data=str(cb.get("data", "")),
                    )
                    active_blocks[wire_idx] = blk
                    out.append(ThinkingStartEvent(content_index=c_idx))
                elif cb_type == "tool_use":
                    has_tool_calls = True
                    blk = _ActiveBlock(
                        kind="tool_use",
                        content_index=c_idx,
                        tool_id=str(cb.get("id", "")),
                        tool_name=str(cb.get("name", "")),
                    )
                    active_blocks[wire_idx] = blk
                    out.append(
                        ToolCallStartEvent(
                            content_index=c_idx, id=blk.tool_id, name=blk.tool_name
                        )
                    )
            elif kind == "content_block_delta":
                wire_idx = int(payload.get("index", 0))
                blk = active_blocks.get(wire_idx)
                if blk is None:
                    return out
                delta = payload.get("delta") or {}
                d_type = delta.get("type")
                if d_type == "text_delta":
                    text_d = str(delta.get("text", ""))
                    for released in shim.feed(text_d):
                        blk.text_parts.append(released)
                        out.append(TextDeltaEvent(content_index=blk.content_index, delta=released))
                elif d_type == "thinking_delta":
                    th_d = str(delta.get("thinking", ""))
                    if th_d:
                        blk.text_parts.append(th_d)
                        out.append(ThinkingDeltaEvent(content_index=blk.content_index, delta=th_d))
                elif d_type == "signature_delta":
                    sig_d = str(delta.get("signature", ""))
                    if sig_d:
                        blk.sig_parts.append(sig_d)
                elif d_type == "input_json_delta":
                    part = str(delta.get("partial_json", ""))
                    if part:
                        blk.arg_parts.append(part)
                        out.append(ToolCallDeltaEvent(content_index=blk.content_index, delta=part))
            elif kind == "content_block_stop":
                wire_idx = int(payload.get("index", 0))
                blk = active_blocks.pop(wire_idx, None)
                if blk is None:
                    return out
                if blk.kind == "text":
                    # If router shim is still holding prefix on this text block and stream continues, flush check happens at EOF
                    tb = TextBlock(text="".join(blk.text_parts))
                    final_blocks.append(tb)
                    out.append(TextEndEvent(content_index=blk.content_index, content=tb))
                elif blk.kind == "thinking":
                    sig = "".join(blk.sig_parts) or None
                    tb_think = ThinkingBlock(thinking="".join(blk.text_parts), signature=sig)
                    final_blocks.append(tb_think)
                    out.append(ThinkingEndEvent(content_index=blk.content_index, content=tb_think))
                elif blk.kind == "redacted_thinking":
                    tb_redacted = ThinkingBlock(
                        thinking="",
                        redacted=True,
                        provider_data={model.provider: {"data": blk.redacted_data}},
                    )
                    final_blocks.append(tb_redacted)
                    out.append(
                        ThinkingEndEvent(content_index=blk.content_index, content=tb_redacted)
                    )
                elif blk.kind == "tool_use":
                    tc_block = parse_tool_block(blk)
                    final_blocks.append(tc_block)
                    out.append(ToolCallEndEvent(content_index=blk.content_index, tool_call=tc_block))
            elif kind == "message_delta":
                delta = payload.get("delta") or {}
                if delta.get("stop_reason") is not None:
                    raw_stop_reason = str(delta["stop_reason"])
                usage_map = merge_anthropic_usage(usage_map, payload.get("usage"))
            elif kind == "message_stop":
                saw_message_stop = True

            return out

        async for raw_chunk in byte_chunks:
            for sse in decoder.push(raw_chunk):
                for ev in process_event(sse.event, sse.data):
                    yield ev

        for sse in decoder.end():
            for ev in process_event(sse.event, sse.data):
                yield ev

        try:
            flushed = shim.flush_or_raise(
                has_tool_calls=has_tool_calls,
                output_tokens=usage_map["output_tokens"],
            )
        except RouterShimError as exc:
            err_partial = AssistantMessage(
                api=self.id,
                provider=model.provider,
                model=model.id,
                response_id=response_id,
                content=final_blocks,
                usage=current_usage(),
                stop_reason="error",
                error_message=str(exc),
                raw_stop_reason=raw_stop_reason,
            )
            yield StreamErrorEvent(
                reason="error",
                error=AIErrorInfo(category="transport", message=str(exc), retryable=True),
                partial=err_partial,
            )
            return

        if flushed:
            released_text = "".join(flushed)
            if final_blocks and final_blocks[-1].type == "text":
                final_blocks[-1].text += released_text
            else:
                c_idx = next_content_idx
                next_content_idx += 1
                yield TextStartEvent(content_index=c_idx)
                yield TextDeltaEvent(content_index=c_idx, delta=released_text)
                tb = TextBlock(text=released_text)
                final_blocks.append(tb)
                yield TextEndEvent(content_index=c_idx, content=tb)

        # Incomplete stream guard
        if (not saw_message_stop or raw_stop_reason is None) and compat.require_finish_reason:
            err_msg = "Incomplete Anthropic SSE stream: EOF reached before message_stop"
            err_partial = AssistantMessage(
                api=self.id,
                provider=model.provider,
                model=model.id,
                response_id=response_id,
                content=final_blocks,
                usage=current_usage(),
                stop_reason="error",
                error_message=err_msg,
                raw_stop_reason=raw_stop_reason,
            )
            yield StreamErrorEvent(
                reason="error",
                error=AIErrorInfo(category="transport", message=err_msg, retryable=True),
                partial=err_partial,
            )
            return

        if raw_stop_reason == "refusal":
            err_msg = "Response refused by Anthropic safety policy"
            err_partial = AssistantMessage(
                api=self.id,
                provider=model.provider,
                model=model.id,
                response_id=response_id,
                content=final_blocks,
                usage=current_usage(),
                stop_reason="error",
                error_message=err_msg,
                raw_stop_reason=raw_stop_reason,
            )
            yield StreamErrorEvent(
                reason="error",
                error=AIErrorInfo(category="content_policy", message=err_msg, retryable=False),
                partial=err_partial,
            )
            return

        if raw_stop_reason == "tool_use" or has_tool_calls:
            stop_reason = "toolUse"
        elif raw_stop_reason == "max_tokens":
            stop_reason = "length"
        else:
            stop_reason = "stop"

        final_msg = AssistantMessage(
            api=self.id,
            provider=model.provider,
            model=model.id,
            response_id=response_id,
            content=final_blocks,
            usage=current_usage(),
            stop_reason=stop_reason,
            raw_stop_reason=raw_stop_reason,
        )
        yield StreamDoneEvent(reason=stop_reason, message=final_msg)
