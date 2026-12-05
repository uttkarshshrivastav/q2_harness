"""OpenAI Chat Completions protocol adapter (/v1/chat/completions).

Also serves OpenAI-compatible local/hosted servers (Ollama, vLLM, DeepSeek, OpenRouter, Groq).
"""

from __future__ import annotations

import json
from typing import Any, AsyncIterator

from harness.providers.accumulator import ToolCallAccumulator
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
    Usage,
)


def _has_tool_history(messages: list[Message]) -> bool:
    for msg in messages:
        if msg.role == "toolResult":
            return True
        if msg.role == "assistant" and any(b.type == "toolCall" for b in msg.content):
            return True
    return False


def _image_to_url_part(img: ImageBlock) -> dict[str, Any]:
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{img.mime_type};base64,{img.data}"},
    }


def _convert_messages(
    system_prompt: str,
    messages: list[Message],
    compat: ResolvedCompat,
) -> list[dict[str, Any]]:
    wire: list[dict[str, Any]] = []
    sys_role = "developer" if compat.supports_developer_role else "system"
    if system_prompt:
        wire.append({"role": sys_role, "content": system_prompt})

    pending_tool_images: list[tuple[str, ImageBlock]] = []

    def flush_tool_images() -> None:
        if not pending_tool_images:
            return
        parts: list[dict[str, Any]] = []
        for tool_name, img in pending_tool_images:
            parts.append({"type": "text", "text": f"[Image from tool {tool_name}]"})
            parts.append(_image_to_url_part(img))
        wire.append({"role": "user", "content": parts})
        pending_tool_images.clear()

    for msg in messages:
        if msg.role != "toolResult":
            flush_tool_images()

        if msg.role == "system":
            wire.append({"role": sys_role, "content": msg.content})
        elif msg.role == "user":
            if isinstance(msg.content, str):
                wire.append({"role": "user", "content": msg.content})
            else:
                parts = [
                    {"type": "text", "text": b.text}
                    if b.type == "text"
                    else _image_to_url_part(b)
                    for b in msg.content
                ]
                wire.append({"role": "user", "content": parts})
        elif msg.role == "assistant":
            text_parts: list[str] = []
            thinking_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            reasoning_details: Any = None

            for block in msg.content:
                if block.type == "text":
                    text_parts.append(block.text)
                elif block.type == "thinking":
                    if block.thinking:
                        thinking_parts.append(block.thinking)
                    if block.provider_data:
                        for pdata in block.provider_data.values():
                            if "reasoning_details" in pdata:
                                reasoning_details = pdata["reasoning_details"]
                elif block.type == "toolCall":
                    tool_calls.append(
                        {
                            "id": block.id,
                            "type": "function",
                            "function": {
                                "name": block.name,
                                "arguments": json.dumps(block.arguments),
                            },
                        }
                    )

            entry: dict[str, Any] = {"role": "assistant"}
            joined_text = "".join(text_parts)
            if joined_text:
                entry["content"] = joined_text
            elif compat.requires_non_null_assistant_content or not tool_calls:
                entry["content"] = ""
            else:
                entry["content"] = None

            if tool_calls:
                entry["tool_calls"] = tool_calls

            if thinking_parts:
                joined_thinking = "".join(thinking_parts)
                for carrier in compat.allowed_reasoning_carriers:
                    if carrier in ("reasoning_content", "reasoning"):
                        entry[carrier] = joined_thinking
                        break
            if reasoning_details is not None and "reasoning_details" in compat.allowed_reasoning_carriers:
                entry["reasoning_details"] = reasoning_details

            wire.append(entry)
        elif msg.role == "toolResult":
            text_chunks: list[str] = []
            for part in msg.content:
                if part.type == "text":
                    text_chunks.append(part.text)
                elif part.type == "image":
                    pending_tool_images.append((msg.tool_name, part))
            wire.append(
                {
                    "role": "tool",
                    "tool_call_id": msg.tool_call_id,
                    "content": "\n".join(text_chunks) if text_chunks else "(see attached image)",
                }
            )

    flush_tool_images()
    return wire


def _parse_openai_usage(raw_usage: dict[str, Any]) -> Usage:
    input_tokens = int(raw_usage.get("prompt_tokens") or 0)
    output_tokens = int(raw_usage.get("completion_tokens") or 0)
    prompt_details = raw_usage.get("prompt_tokens_details") or {}
    cached_tokens = int(prompt_details.get("cached_tokens") or 0)
    completion_details = raw_usage.get("completion_tokens_details") or {}
    reasoning_raw = completion_details.get("reasoning_tokens")
    reasoning_tokens = int(reasoning_raw) if reasoning_raw is not None else None
    non_cached = max(0, input_tokens - cached_tokens)
    total_tokens = int(raw_usage.get("total_tokens") or (input_tokens + output_tokens))
    return Usage(
        non_cached_input=non_cached,
        cache_read=cached_tokens,
        cache_write=0,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
        total_tokens=total_tokens,
    )


class OpenAICompletionsAdapter:
    """Bidirectional adapter for OpenAI Chat Completions and compatible endpoints."""

    id = "openai-completions"

    def protocol_defaults(self) -> dict[str, Any]:
        return {
            "supports_store": False,
            "supports_developer_role": False,
            "max_tokens_field": "max_completion_tokens",
            "thinking_format": "openai",
            "supports_usage_in_streaming": True,
            "require_finish_reason": True,
            "requires_non_null_assistant_content": False,
            "requires_tools_with_tool_history": False,
            "supports_strict_tools": False,
            "supports_prompt_cache_key": False,
            "allowed_reasoning_carriers": ("reasoning_content", "reasoning"),
            "allow_missing_tool_index": True,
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
        url = f"{route.base_url.rstrip('/')}/chat/completions"
        url, headers = apply_auth(url, route, options)

        wire_messages = _convert_messages(context.system_prompt, sanitized_messages, compat)
        body: dict[str, Any] = {
            "model": model.id,
            "messages": wire_messages,
            "stream": True,
        }
        if compat.supports_usage_in_streaming:
            body["stream_options"] = {"include_usage": True}

        max_tokens = options.max_output_tokens or model.max_output_tokens
        body[compat.max_tokens_field] = max_tokens

        if options.temperature is not None:
            body["temperature"] = options.temperature
        if compat.supports_store:
            body["store"] = False
        if compat.supports_prompt_cache_key and options.prompt_cache_key:
            body["prompt_cache_key"] = options.prompt_cache_key

        if options.reasoning_effort and model.capabilities.reasoning:
            if compat.thinking_format == "openrouter":
                body["reasoning"] = {"effort": options.reasoning_effort}
            else:
                body["reasoning_effort"] = options.reasoning_effort

        if context.tools:
            tools_wire: list[dict[str, Any]] = []
            for tool in context.tools:
                fn_obj: dict[str, Any] = {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                }
                if tool.strict and compat.supports_strict_tools:
                    fn_obj["strict"] = True
                tools_wire.append({"type": "function", "function": fn_obj})
            body["tools"] = tools_wire
        elif compat.requires_tools_with_tool_history and _has_tool_history(sanitized_messages):
            body["tools"] = []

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
        acc = ToolCallAccumulator(allow_missing_index=compat.allow_missing_tool_index)

        response_id: str | None = None
        usage = Usage()
        raw_finish_reason: str | None = None

        text_parts: list[str] = []
        thinking_parts: list[str] = []
        thinking_open = False
        thinking_idx: int | None = None
        text_open = False
        text_idx: int | None = None
        tool_slot_to_content_idx: dict[int, int] = {}
        next_content_idx = 0
        reasoning_details_bag: list[Any] = []

        partial = AssistantMessage(
            api=self.id,
            provider=model.provider,
            model=model.id,
            stop_reason="pending",
        )
        yield StreamStartEvent(partial=partial)

        def build_partial_content(tool_blocks: list[ToolCallBlock] | None = None) -> list[AssistantContent]:
            blocks: list[AssistantContent] = []
            if thinking_parts:
                pdata = (
                    {model.provider: {"reasoning_details": reasoning_details_bag}}
                    if reasoning_details_bag
                    else None
                )
                blocks.append(ThinkingBlock(thinking="".join(thinking_parts), provider_data=pdata))
            if text_parts:
                blocks.append(TextBlock(text="".join(text_parts)))
            if tool_blocks:
                blocks.extend(tool_blocks)
            return blocks

        def process_event_data(raw_data: str) -> list[AssistantMessageEvent]:
            nonlocal response_id, usage, raw_finish_reason
            nonlocal thinking_open, thinking_idx, text_open, text_idx, next_content_idx
            out: list[AssistantMessageEvent] = []
            if raw_data == "[DONE]":
                return out
            try:
                chunk = json.loads(raw_data)
            except json.JSONDecodeError as exc:
                raise ProtocolParseError(f"Invalid JSON in SSE frame: {exc}") from exc

            if not isinstance(chunk, dict):
                raise ProtocolParseError("SSE JSON frame must be an object")

            if "error" in chunk and chunk["error"] is not None:
                err = chunk["error"]
                msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                raise ProtocolParseError(f"Upstream stream error frame: {msg}")

            if chunk.get("id") and response_id is None:
                response_id = str(chunk["id"])

            if isinstance(chunk.get("usage"), dict):
                usage = _parse_openai_usage(chunk["usage"])

            choices = chunk.get("choices") or []
            if not choices:
                return out

            choice = choices[0]
            if isinstance(choice.get("usage"), dict):
                usage = _parse_openai_usage(choice["usage"])

            if choice.get("finish_reason") is not None:
                raw_finish_reason = str(choice["finish_reason"])

            delta = choice.get("delta") or {}

            # Reasoning deltas (check reasoning_content / reasoning / reasoning_details)
            reasoning_delta: str | None = None
            for key in ("reasoning_content", "reasoning"):
                val = delta.get(key)
                if isinstance(val, str) and val:
                    reasoning_delta = val
                    break
            if isinstance(delta.get("reasoning_details"), list):
                reasoning_details_bag.extend(delta["reasoning_details"])
                if reasoning_delta is None:
                    extracted = [
                        d.get("text", "")
                        for d in delta["reasoning_details"]
                        if isinstance(d, dict) and d.get("text")
                    ]
                    if extracted:
                        reasoning_delta = "".join(extracted)

            if reasoning_delta:
                if not thinking_open:
                    thinking_idx = next_content_idx
                    next_content_idx += 1
                    thinking_open = True
                    out.append(ThinkingStartEvent(content_index=thinking_idx))
                thinking_parts.append(reasoning_delta)
                out.append(ThinkingDeltaEvent(content_index=thinking_idx or 0, delta=reasoning_delta))

            # Text content delta (buffered through RouterShimBuffer)
            content_delta = delta.get("content")
            if isinstance(content_delta, str) and content_delta:
                if thinking_open:
                    pdata = (
                        {model.provider: {"reasoning_details": reasoning_details_bag}}
                        if reasoning_details_bag
                        else None
                    )
                    out.append(
                        ThinkingEndEvent(
                            content_index=thinking_idx or 0,
                            content=ThinkingBlock(thinking="".join(thinking_parts), provider_data=pdata),
                        )
                    )
                    thinking_open = False
                for released in shim.feed(content_delta):
                    if not text_open:
                        text_idx = next_content_idx
                        next_content_idx += 1
                        text_open = True
                        out.append(TextStartEvent(content_index=text_idx))
                    text_parts.append(released)
                    out.append(TextDeltaEvent(content_index=text_idx or 0, delta=released))

            # Tool call deltas
            for tc_delta in delta.get("tool_calls") or []:
                if thinking_open:
                    pdata = (
                        {model.provider: {"reasoning_details": reasoning_details_bag}}
                        if reasoning_details_bag
                        else None
                    )
                    out.append(
                        ThinkingEndEvent(
                            content_index=thinking_idx or 0,
                            content=ThinkingBlock(thinking="".join(thinking_parts), provider_data=pdata),
                        )
                    )
                    thinking_open = False
                if text_open:
                    out.append(
                        TextEndEvent(
                            content_index=text_idx or 0,
                            content=TextBlock(text="".join(text_parts)),
                        )
                    )
                    text_open = False

                slot, entry, is_new = acc.feed(tc_delta)
                if is_new:
                    c_idx = next_content_idx
                    next_content_idx += 1
                    tool_slot_to_content_idx[slot] = c_idx
                    out.append(
                        ToolCallStartEvent(
                            content_index=c_idx,
                            id=entry.id,
                            name=entry.name,
                        )
                    )
                fn_delta = (tc_delta.get("function") or {}).get("arguments")
                if isinstance(fn_delta, str) and fn_delta:
                    out.append(
                        ToolCallDeltaEvent(
                            content_index=tool_slot_to_content_idx[slot],
                            delta=fn_delta,
                        )
                    )

            return out

        async for raw_chunk in byte_chunks:
            for sse in decoder.push(raw_chunk):
                for ev in process_event_data(sse.data):
                    yield ev

        for sse in decoder.end():
            for ev in process_event_data(sse.data):
                yield ev

        # Flush router shim buffer at EOF
        try:
            flushed_shim = shim.flush_or_raise(
                has_tool_calls=acc.has_calls(),
                output_tokens=usage.output_tokens,
            )
        except RouterShimError as exc:
            err_partial = AssistantMessage(
                api=self.id,
                provider=model.provider,
                model=model.id,
                response_id=response_id,
                content=build_partial_content(),
                usage=usage,
                stop_reason="error",
                error_message=str(exc),
                raw_stop_reason=raw_finish_reason,
            )
            yield StreamErrorEvent(
                reason="error",
                error=AIErrorInfo(category="transport", message=str(exc), retryable=True),
                partial=err_partial,
            )
            return

        for released in flushed_shim:
            if not text_open:
                text_idx = next_content_idx
                next_content_idx += 1
                text_open = True
                yield TextStartEvent(content_index=text_idx)
            text_parts.append(released)
            yield TextDeltaEvent(content_index=text_idx or 0, delta=released)

        # Close open thinking/text blocks
        if thinking_open:
            pdata = (
                {model.provider: {"reasoning_details": reasoning_details_bag}}
                if reasoning_details_bag
                else None
            )
            yield ThinkingEndEvent(
                content_index=thinking_idx or 0,
                content=ThinkingBlock(thinking="".join(thinking_parts), provider_data=pdata),
            )
            thinking_open = False

        if text_open:
            yield TextEndEvent(
                content_index=text_idx or 0,
                content=TextBlock(text="".join(text_parts)),
            )
            text_open = False

        # Drop guard: missing finish_reason means incomplete/truncated stream
        if raw_finish_reason is None and compat.require_finish_reason:
            err_msg = "Incomplete SSE stream: EOF reached without finish_reason"
            err_partial = AssistantMessage(
                api=self.id,
                provider=model.provider,
                model=model.id,
                response_id=response_id,
                content=build_partial_content(),
                usage=usage,
                stop_reason="error",
                error_message=err_msg,
                raw_stop_reason=None,
            )
            yield StreamErrorEvent(
                reason="error",
                error=AIErrorInfo(category="transport", message=err_msg, retryable=True),
                partial=err_partial,
            )
            return

        if raw_finish_reason == "content_filter":
            err_msg = "Response blocked by upstream content filter"
            err_partial = AssistantMessage(
                api=self.id,
                provider=model.provider,
                model=model.id,
                response_id=response_id,
                content=build_partial_content(),
                usage=usage,
                stop_reason="error",
                error_message=err_msg,
                raw_stop_reason=raw_finish_reason,
            )
            yield StreamErrorEvent(
                reason="error",
                error=AIErrorInfo(category="content_policy", message=err_msg, retryable=False),
                partial=err_partial,
            )
            return

        final_tool_calls = acc.finalize_all()
        ordered_c_idxs = [tool_slot_to_content_idx[slot] for slot in sorted(tool_slot_to_content_idx)]
        for idx_in_list, tc_block in enumerate(final_tool_calls):
            c_idx = (
                ordered_c_idxs[idx_in_list]
                if idx_in_list < len(ordered_c_idxs)
                else next_content_idx + idx_in_list
            )
            yield ToolCallEndEvent(content_index=c_idx, tool_call=tc_block)

        if raw_finish_reason in ("tool_calls", "function_call") or final_tool_calls:
            stop_reason = "toolUse"
        elif raw_finish_reason == "length":
            stop_reason = "length"
        else:
            stop_reason = "stop"

        final_msg = AssistantMessage(
            api=self.id,
            provider=model.provider,
            model=model.id,
            response_id=response_id,
            content=build_partial_content(final_tool_calls),
            usage=usage,
            stop_reason=stop_reason,
            raw_stop_reason=raw_finish_reason,
        )
        yield StreamDoneEvent(reason=stop_reason, message=final_msg)
