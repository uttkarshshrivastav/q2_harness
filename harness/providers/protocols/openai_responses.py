"""OpenAI Responses protocol adapter (/v1/responses)."""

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


def _convert_input(
    system_prompt: str,
    messages: list[Message],
) -> tuple[str | None, list[dict[str, Any]]]:
    instructions: list[str] = [system_prompt] if system_prompt else []
    items: list[dict[str, Any]] = []

    for msg in messages:
        if msg.role == "system":
            if msg.content:
                instructions.append(msg.content)
        elif msg.role == "user":
            if isinstance(msg.content, str):
                items.append(
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": msg.content}],
                    }
                )
            else:
                parts = [
                    {"type": "input_text", "text": b.text}
                    if b.type == "text"
                    else {
                        "type": "input_image",
                        "image_url": f"data:{b.mime_type};base64,{b.data}",
                    }
                    for b in msg.content
                ]
                items.append({"type": "message", "role": "user", "content": parts})
        elif msg.role == "assistant":
            for block in msg.content:
                if block.type == "thinking":
                    pdata = next(iter((block.provider_data or {}).values()), {})
                    reasoning_item: dict[str, Any] = {
                        "type": "reasoning",
                        "summary": [{"type": "summary_text", "text": block.thinking}]
                        if block.thinking
                        else [],
                    }
                    if "item_id" in pdata:
                        reasoning_item["id"] = pdata["item_id"]
                    if "encrypted_content" in pdata:
                        reasoning_item["encrypted_content"] = pdata["encrypted_content"]
                    elif block.signature:
                        reasoning_item["encrypted_content"] = block.signature
                    items.append(reasoning_item)
                elif block.type == "text":
                    pdata = next(iter((block.provider_data or {}).values()), {})
                    msg_item: dict[str, Any] = {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": block.text}],
                    }
                    if "item_id" in pdata:
                        msg_item["id"] = pdata["item_id"]
                    items.append(msg_item)
                elif block.type == "toolCall":
                    pdata = next(iter((block.provider_data or {}).values()), {})
                    fc_item: dict[str, Any] = {
                        "type": "function_call",
                        "call_id": block.id,
                        "name": block.name,
                        "arguments": json.dumps(block.arguments),
                    }
                    if "item_id" in pdata:
                        fc_item["id"] = pdata["item_id"]
                    items.append(fc_item)
        elif msg.role == "toolResult":
            text_chunks = [p.text for p in msg.content if p.type == "text"]
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": msg.tool_call_id,
                    "output": "\n".join(text_chunks) if text_chunks else "(see attached image)",
                }
            )
            for p in msg.content:
                if p.type == "image":
                    items.append(
                        {
                            "type": "message",
                            "role": "user",
                            "content": [
                                {
                                    "type": "input_image",
                                    "image_url": f"data:{p.mime_type};base64,{p.data}",
                                }
                            ],
                        }
                    )

    joined_inst = "\n\n".join(instructions) if instructions else None
    return joined_inst, items


def _parse_responses_usage(raw: dict[str, Any] | None) -> Usage:
    if not raw:
        return Usage()
    input_tokens = int(raw.get("input_tokens") or 0)
    output_tokens = int(raw.get("output_tokens") or 0)
    in_details = raw.get("input_tokens_details") or {}
    cached = int(in_details.get("cached_tokens") or 0)
    out_details = raw.get("output_tokens_details") or {}
    r_raw = out_details.get("reasoning_tokens")
    reasoning_tokens = int(r_raw) if r_raw is not None else None
    total_tokens = int(raw.get("total_tokens") or (input_tokens + output_tokens))
    return Usage(
        non_cached_input=max(0, input_tokens - cached),
        cache_read=cached,
        cache_write=0,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
        total_tokens=total_tokens,
    )


@dataclass
class _RespItem:
    item_type: str  # "message" | "reasoning" | "function_call"
    item_id: str | None
    content_index: int
    call_id: str = ""
    name: str = ""
    parts: list[str] = field(default_factory=list)
    encrypted_content: str | None = None


class OpenAIResponsesAdapter:
    """Bidirectional adapter for OpenAI Responses API (/v1/responses)."""

    id = "openai-responses"

    def protocol_defaults(self) -> dict[str, Any]:
        return {
            "supports_store": False,
            "require_finish_reason": True,
            "supports_strict_tools": True,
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
        url = f"{route.base_url.rstrip('/')}/responses"
        url, headers = apply_auth(url, route, options)

        instructions, input_items = _convert_input(context.system_prompt, sanitized_messages)
        body: dict[str, Any] = {
            "model": model.id,
            "input": input_items,
            "max_output_tokens": options.max_output_tokens or model.max_output_tokens,
            "stream": True,
            "store": False if compat.supports_store else False,
        }
        if instructions:
            body["instructions"] = instructions
        if options.temperature is not None:
            body["temperature"] = options.temperature
        if options.reasoning_effort and model.capabilities.reasoning:
            body["reasoning"] = {"effort": options.reasoning_effort}
        if compat.supports_prompt_cache_key and options.prompt_cache_key:
            body["prompt_cache_key"] = options.prompt_cache_key
        if context.tools:
            body["tools"] = [
                {
                    "type": "function",
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                    **({"strict": True} if (t.strict and compat.supports_strict_tools) else {}),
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
        usage = Usage()
        terminal_status: str | None = None
        incomplete_reason: str | None = None
        error_msg: str | None = None

        items_by_id: dict[str, _RespItem] = {}
        items_by_out_idx: dict[int, _RespItem] = {}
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

        def lookup_item(payload: dict[str, Any]) -> _RespItem | None:
            item_id = payload.get("item_id")
            if item_id and str(item_id) in items_by_id:
                return items_by_id[str(item_id)]
            out_idx = payload.get("output_index")
            if isinstance(out_idx, int) and out_idx in items_by_out_idx:
                return items_by_out_idx[out_idx]
            return None

        def process_event(ev_name: str | None, raw_data: str) -> list[AssistantMessageEvent]:
            nonlocal response_id, usage, terminal_status, incomplete_reason, error_msg
            nonlocal has_tool_calls, next_content_idx
            out: list[AssistantMessageEvent] = []
            if raw_data == "[DONE]":
                return out
            try:
                payload = json.loads(raw_data)
            except json.JSONDecodeError as exc:
                raise ProtocolParseError(f"Invalid JSON in Responses SSE frame: {exc}") from exc
            if not isinstance(payload, dict):
                raise ProtocolParseError("Responses SSE frame must be a JSON object")

            kind = payload.get("type") or ev_name
            if kind == "error":
                err = payload.get("error") or payload
                msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                raise ProtocolParseError(f"Responses stream error: {msg}")

            if kind == "response.created":
                resp_obj = payload.get("response") or {}
                if resp_obj.get("id"):
                    response_id = str(resp_obj["id"])
            elif kind == "response.output_item.added":
                item = payload.get("item") or {}
                out_idx = int(payload.get("output_index", 0))
                item_type = str(item.get("type", "message"))
                item_id = str(item["id"]) if item.get("id") else None
                c_idx = next_content_idx
                next_content_idx += 1

                state = _RespItem(
                    item_type=item_type,
                    item_id=item_id,
                    content_index=c_idx,
                    call_id=str(item.get("call_id", item_id or "")),
                    name=str(item.get("name", "")),
                    encrypted_content=item.get("encrypted_content"),
                )
                if item_id:
                    items_by_id[item_id] = state
                items_by_out_idx[out_idx] = state

                if item_type == "message":
                    out.append(TextStartEvent(content_index=c_idx))
                elif item_type == "reasoning":
                    out.append(ThinkingStartEvent(content_index=c_idx))
                elif item_type == "function_call":
                    has_tool_calls = True
                    out.append(
                        ToolCallStartEvent(
                            content_index=c_idx, id=state.call_id, name=state.name
                        )
                    )
            elif kind in ("response.output_text.delta",):
                state = lookup_item(payload)
                if state is not None:
                    delta_txt = str(payload.get("delta", ""))
                    for released in shim.feed(delta_txt):
                        state.parts.append(released)
                        out.append(TextDeltaEvent(content_index=state.content_index, delta=released))
            elif kind in (
                "response.reasoning_summary_text.delta",
                "response.reasoning_text.delta",
            ):
                state = lookup_item(payload)
                if state is not None:
                    delta_th = str(payload.get("delta", ""))
                    if delta_th:
                        state.parts.append(delta_th)
                        out.append(
                            ThinkingDeltaEvent(content_index=state.content_index, delta=delta_th)
                        )
            elif kind == "response.function_call_arguments.delta":
                state = lookup_item(payload)
                if state is not None:
                    delta_arg = str(payload.get("delta", ""))
                    if delta_arg:
                        state.parts.append(delta_arg)
                        out.append(
                            ToolCallDeltaEvent(content_index=state.content_index, delta=delta_arg)
                        )
            elif kind == "response.output_item.done":
                item = payload.get("item") or {}
                out_idx = int(payload.get("output_index", 0))
                item_id = str(item["id"]) if item.get("id") else None
                state = (
                    items_by_id.get(item_id) if item_id and item_id in items_by_id else items_by_out_idx.get(out_idx)
                )
                if state is None:
                    return out
                pdata = {model.provider: {"item_id": item_id}} if item_id else None

                if state.item_type == "message":
                    txt = "".join(state.parts)
                    if not txt and isinstance(item.get("content"), list):
                        txt = "".join(
                            c.get("text", "")
                            for c in item["content"]
                            if isinstance(c, dict) and c.get("type") == "output_text"
                        )
                    tb = TextBlock(text=txt, provider_data=pdata)
                    final_blocks.append(tb)
                    out.append(TextEndEvent(content_index=state.content_index, content=tb))
                elif state.item_type == "reasoning":
                    enc = item.get("encrypted_content") or state.encrypted_content
                    th_pdata: dict[str, dict[str, Any]] | None = None
                    if item_id or enc:
                        bag: dict[str, Any] = {}
                        if item_id:
                            bag["item_id"] = item_id
                        if enc:
                            bag["encrypted_content"] = enc
                        th_pdata = {model.provider: bag}
                    txt = "".join(state.parts)
                    if not txt and isinstance(item.get("summary"), list):
                        txt = "".join(
                            s.get("text", "")
                            for s in item["summary"]
                            if isinstance(s, dict)
                        )
                    th_blk = ThinkingBlock(
                        thinking=txt,
                        signature=str(enc) if enc else None,
                        provider_data=th_pdata,
                    )
                    final_blocks.append(th_blk)
                    out.append(ThinkingEndEvent(content_index=state.content_index, content=th_blk))
                elif state.item_type == "function_call":
                    raw_args = ("".join(state.parts) or str(item.get("arguments", ""))).strip()
                    call_id = str(item.get("call_id") or state.call_id)
                    name = str(item.get("name") or state.name)
                    if not raw_args:
                        tc_blk = ToolCallBlock(
                            id=call_id, name=name, arguments={}, provider_data=pdata
                        )
                    else:
                        try:
                            parsed = json.loads(raw_args)
                            if not isinstance(parsed, dict):
                                raise ValueError("Tool arguments must be a JSON object")
                            tc_blk = ToolCallBlock(
                                id=call_id, name=name, arguments=parsed, provider_data=pdata
                            )
                        except Exception as exc:
                            tc_blk = ToolCallBlock(
                                id=call_id,
                                name=name,
                                arguments={},
                                arguments_error=f"{exc}\n\nReceived arguments:\n{raw_args}",
                                provider_data=pdata,
                            )
                    final_blocks.append(tc_blk)
                    out.append(ToolCallEndEvent(content_index=state.content_index, tool_call=tc_blk))
            elif kind in ("response.completed", "response.incomplete", "response.failed"):
                resp_obj = payload.get("response") or {}
                if resp_obj.get("id"):
                    response_id = str(resp_obj["id"])
                usage = _parse_responses_usage(resp_obj.get("usage"))
                terminal_status = str(resp_obj.get("status") or kind.split(".")[-1])
                inc = resp_obj.get("incomplete_details") or {}
                if isinstance(inc, dict) and inc.get("reason"):
                    incomplete_reason = str(inc["reason"])
                err = resp_obj.get("error") or {}
                if isinstance(err, dict) and err.get("message"):
                    error_msg = str(err["message"])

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
                output_tokens=usage.output_tokens,
            )
        except RouterShimError as exc:
            err_partial = AssistantMessage(
                api=self.id,
                provider=model.provider,
                model=model.id,
                response_id=response_id,
                content=final_blocks,
                usage=usage,
                stop_reason="error",
                error_message=str(exc),
                raw_stop_reason=terminal_status,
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

        if terminal_status is None and compat.require_finish_reason:
            err_msg = "Incomplete Responses SSE stream: EOF without response.completed"
            err_partial = AssistantMessage(
                api=self.id,
                provider=model.provider,
                model=model.id,
                response_id=response_id,
                content=final_blocks,
                usage=usage,
                stop_reason="error",
                error_message=err_msg,
            )
            yield StreamErrorEvent(
                reason="error",
                error=AIErrorInfo(category="transport", message=err_msg, retryable=True),
                partial=err_partial,
            )
            return

        if terminal_status == "failed":
            msg_str = error_msg or "Responses stream failed"
            err_partial = AssistantMessage(
                api=self.id,
                provider=model.provider,
                model=model.id,
                response_id=response_id,
                content=final_blocks,
                usage=usage,
                stop_reason="error",
                error_message=msg_str,
                raw_stop_reason=terminal_status,
            )
            yield StreamErrorEvent(
                reason="error",
                error=AIErrorInfo(category="server_error", message=msg_str, retryable=True),
                partial=err_partial,
            )
            return

        if terminal_status == "incomplete" and incomplete_reason == "content_filter":
            msg_str = "Response blocked by content filter"
            err_partial = AssistantMessage(
                api=self.id,
                provider=model.provider,
                model=model.id,
                response_id=response_id,
                content=final_blocks,
                usage=usage,
                stop_reason="error",
                error_message=msg_str,
                raw_stop_reason="content_filter",
            )
            yield StreamErrorEvent(
                reason="error",
                error=AIErrorInfo(category="content_policy", message=msg_str, retryable=False),
                partial=err_partial,
            )
            return

        if has_tool_calls:
            stop_reason = "toolUse"
        elif terminal_status == "incomplete":
            stop_reason = "length"
        else:
            stop_reason = "stop"

        final_msg = AssistantMessage(
            api=self.id,
            provider=model.provider,
            model=model.id,
            response_id=response_id,
            content=final_blocks,
            usage=usage,
            stop_reason=stop_reason,
            raw_stop_reason=incomplete_reason or terminal_status,
        )
        yield StreamDoneEvent(reason=stop_reason, message=final_msg)
