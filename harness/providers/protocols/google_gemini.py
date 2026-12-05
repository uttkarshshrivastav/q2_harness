"""Google Gemini generateContent protocol adapter (streamGenerateContent?alt=sse)."""

from __future__ import annotations

import json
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
    ToolCallEndEvent,
    ToolCallStartEvent,
    ToolResultMessage,
    Usage,
)

_UNSUPPORTED_GEMINI_SCHEMA_KEYS = {
    "$schema",
    "$id",
    "$defs",
    "definitions",
    "additionalProperties",
    "default",
    "title",
    "examples",
}


def retain_thought_signature(existing: str | None, incoming: str | None) -> str | None:
    """Gemini may send thoughtSignature only on the first delta of a part; never overwrite with None."""
    return incoming if isinstance(incoming, str) and incoming else existing


def sanitize_gemini_schema(schema: Any) -> Any:
    """Sanitize JSON Schema for Gemini VALIDATED tool-schema constraints."""
    if not isinstance(schema, dict):
        return schema

    out: dict[str, Any] = {}
    for key, val in schema.items():
        if key in _UNSUPPORTED_GEMINI_SCHEMA_KEYS:
            continue
        if key == "const":
            out["enum"] = [val]
            continue
        if key == "type" and isinstance(val, list):
            non_null = [t for t in val if t != "null"]
            out["type"] = non_null[0] if non_null else "string"
            if "null" in val:
                out["nullable"] = True
            continue
        if key == "anyOf" and isinstance(val, list):
            non_null_opts = [
                opt for opt in val if not (isinstance(opt, dict) and opt.get("type") == "null")
            ]
            has_null = len(non_null_opts) < len(val)
            if len(non_null_opts) == 1 and isinstance(non_null_opts[0], dict):
                merged = sanitize_gemini_schema(non_null_opts[0])
                if has_null:
                    merged["nullable"] = True
                out.update(merged)
                continue
            out[key] = [sanitize_gemini_schema(v) for v in non_null_opts]
            continue
        if key == "properties" and isinstance(val, dict):
            out[key] = {pk: sanitize_gemini_schema(pv) for pk, pv in val.items()}
        elif key == "items":
            out[key] = sanitize_gemini_schema(val)
        elif isinstance(val, dict):
            out[key] = sanitize_gemini_schema(val)
        elif isinstance(val, list):
            out[key] = [sanitize_gemini_schema(v) for v in val]
        else:
            out[key] = val
    return out


def _get_thought_sig(block: Any) -> str | None:
    sig = getattr(block, "signature", None)
    if isinstance(sig, str) and sig:
        return sig
    pdata = getattr(block, "provider_data", None)
    if isinstance(pdata, dict):
        for bag in pdata.values():
            if isinstance(bag, dict) and isinstance(bag.get("thoughtSignature"), str):
                return bag["thoughtSignature"]
    return None


def _inline_image_part(img: ImageBlock) -> dict[str, Any]:
    return {"inlineData": {"mimeType": img.mime_type, "data": img.data}}


def _convert_contents(
    system_prompt: str,
    messages: list[Message],
    model: ModelSpec,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    sys_parts: list[dict[str, Any]] = []
    if system_prompt:
        sys_parts.append({"text": system_prompt})

    contents: list[dict[str, Any]] = []
    is_gemini_3_plus = "gemini-3" in model.id.lower()

    i = 0
    n = len(messages)
    while i < n:
        msg = messages[i]
        if msg.role == "system":
            if msg.content:
                sys_parts.append({"text": msg.content})
            i += 1
        elif msg.role == "user":
            if isinstance(msg.content, str):
                parts: list[dict[str, Any]] = [{"text": msg.content}]
            else:
                parts = [
                    {"text": b.text} if b.type == "text" else _inline_image_part(b)
                    for b in msg.content
                ]
            contents.append({"role": "user", "parts": parts})
            i += 1
        elif msg.role == "assistant":
            parts = []
            for block in msg.content:
                sig = _get_thought_sig(block)
                if block.type == "thinking":
                    p: dict[str, Any] = {"thought": True, "text": block.thinking}
                    if sig:
                        p["thoughtSignature"] = sig
                    parts.append(p)
                elif block.type == "text":
                    p = {"text": block.text}
                    if sig:
                        p["thoughtSignature"] = sig
                    parts.append(p)
                elif block.type == "toolCall":
                    fc: dict[str, Any] = {"name": block.name, "args": block.arguments}
                    if block.id:
                        fc["id"] = block.id
                    p = {"functionCall": fc}
                    if sig:
                        p["thoughtSignature"] = sig
                    parts.append(p)
            contents.append({"role": "model", "parts": parts or [{"text": ""}]})
            i += 1
        elif msg.role == "toolResult":
            fn_parts: list[dict[str, Any]] = []
            trailing_images: list[dict[str, Any]] = []
            while i < n and messages[i].role == "toolResult":
                tr = messages[i]
                assert isinstance(tr, ToolResultMessage)
                texts = [p.text for p in tr.content if p.type == "text"]
                imgs = [_inline_image_part(p) for p in tr.content if p.type == "image"]
                resp_payload: dict[str, Any] = (
                    {"error": "\n".join(texts) or "error"}
                    if tr.is_error
                    else {"output": "\n".join(texts) or ("(see image)" if imgs else "")}
                )
                fn_resp: dict[str, Any] = {
                    "name": tr.tool_name,
                    "response": resp_payload,
                }
                if tr.tool_call_id:
                    fn_resp["id"] = tr.tool_call_id
                if imgs:
                    if is_gemini_3_plus:
                        fn_resp["parts"] = imgs
                    else:
                        trailing_images.extend(imgs)
                fn_parts.append({"functionResponse": fn_resp})
                i += 1
            contents.append({"role": "user", "parts": fn_parts})
            if trailing_images:
                contents.append(
                    {
                        "role": "user",
                        "parts": [{"text": "(Tool output images)"}, *trailing_images],
                    }
                )
        else:
            i += 1

    sys_inst = {"parts": sys_parts} if sys_parts else None
    return sys_inst, contents


def _parse_gemini_usage(meta: dict[str, Any] | None) -> Usage:
    if not meta:
        return Usage()
    prompt_tokens = int(meta.get("promptTokenCount") or 0)
    cached_tokens = int(meta.get("cachedContentTokenCount") or 0)
    candidates_tokens = int(meta.get("candidatesTokenCount") or 0)
    thoughts_raw = meta.get("thoughtsTokenCount")
    thoughts_tokens = int(thoughts_raw) if thoughts_raw is not None else None
    output_tokens = candidates_tokens + (thoughts_tokens or 0)
    total_tokens = int(meta.get("totalTokenCount") or (prompt_tokens + output_tokens))
    return Usage(
        non_cached_input=max(0, prompt_tokens - cached_tokens),
        cache_read=cached_tokens,
        cache_write=0,
        input_tokens=prompt_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=thoughts_tokens,
        total_tokens=total_tokens,
    )


class GoogleGeminiAdapter:
    """Bidirectional adapter for Google Gemini generateContent SSE API."""

    id = "google-gemini"

    def protocol_defaults(self) -> dict[str, Any]:
        return {
            "require_finish_reason": True,
            "tool_schema_sanitizer": "gemini",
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
        url = f"{route.base_url.rstrip('/')}/models/{model.id}:streamGenerateContent?alt=sse"
        url, headers = apply_auth(url, route, options)

        sys_inst, contents = _convert_contents(
            context.system_prompt, sanitized_messages, model
        )
        gen_cfg: dict[str, Any] = {
            "maxOutputTokens": options.max_output_tokens or model.max_output_tokens,
        }
        if options.temperature is not None:
            gen_cfg["temperature"] = options.temperature
        if options.thinking_budget is not None and model.capabilities.reasoning:
            gen_cfg["thinkingConfig"] = {
                "thinkingBudget": options.thinking_budget,
                "includeThoughts": True,
            }

        body: dict[str, Any] = {
            "contents": contents,
            "generationConfig": gen_cfg,
        }
        if sys_inst is not None:
            body["systemInstruction"] = sys_inst
        if context.tools:
            body["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t.name,
                            "description": t.description,
                            "parameters": sanitize_gemini_schema(t.parameters),
                        }
                        for t in context.tools
                    ]
                }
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
        raw_finish_reason: str | None = None

        thinking_parts: list[str] = []
        thinking_sig: str | None = None
        thinking_open = False
        thinking_idx: int | None = None

        text_parts: list[str] = []
        text_sig: str | None = None
        text_open = False
        text_idx: int | None = None

        tool_calls: list[ToolCallBlock] = []
        tool_call_counter = 0
        next_content_idx = 0

        partial = AssistantMessage(
            api=self.id,
            provider=model.provider,
            model=model.id,
            stop_reason="pending",
        )
        yield StreamStartEvent(partial=partial)

        def build_content() -> list[AssistantContent]:
            blocks: list[AssistantContent] = []
            if thinking_parts:
                pdata = (
                    {model.provider: {"thoughtSignature": thinking_sig}}
                    if thinking_sig
                    else None
                )
                blocks.append(
                    ThinkingBlock(
                        thinking="".join(thinking_parts),
                        signature=thinking_sig,
                        provider_data=pdata,
                    )
                )
            if text_parts:
                pdata = (
                    {model.provider: {"thoughtSignature": text_sig}}
                    if text_sig
                    else None
                )
                blocks.append(TextBlock(text="".join(text_parts), provider_data=pdata))
            blocks.extend(tool_calls)
            return blocks

        def close_thinking(out: list[AssistantMessageEvent]) -> None:
            nonlocal thinking_open
            if not thinking_open:
                return
            pdata = (
                {model.provider: {"thoughtSignature": thinking_sig}}
                if thinking_sig
                else None
            )
            out.append(
                ThinkingEndEvent(
                    content_index=thinking_idx or 0,
                    content=ThinkingBlock(
                        thinking="".join(thinking_parts),
                        signature=thinking_sig,
                        provider_data=pdata,
                    ),
                )
            )
            thinking_open = False

        def close_text(out: list[AssistantMessageEvent]) -> None:
            nonlocal text_open
            if not text_open:
                return
            pdata = (
                {model.provider: {"thoughtSignature": text_sig}} if text_sig else None
            )
            out.append(
                TextEndEvent(
                    content_index=text_idx or 0,
                    content=TextBlock(text="".join(text_parts), provider_data=pdata),
                )
            )
            text_open = False

        def process_frame(raw_data: str) -> list[AssistantMessageEvent]:
            nonlocal response_id, usage, raw_finish_reason
            nonlocal thinking_sig, thinking_open, thinking_idx
            nonlocal text_sig, text_open, text_idx
            nonlocal tool_call_counter, next_content_idx
            out: list[AssistantMessageEvent] = []
            try:
                chunk = json.loads(raw_data)
            except json.JSONDecodeError as exc:
                raise ProtocolParseError(f"Invalid JSON in Gemini SSE frame: {exc}") from exc
            if not isinstance(chunk, dict):
                raise ProtocolParseError("Gemini SSE frame must be a JSON object")

            if "error" in chunk and chunk["error"] is not None:
                err = chunk["error"]
                msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                raise ProtocolParseError(f"Gemini stream error: {msg}")

            if chunk.get("responseId") and response_id is None:
                response_id = str(chunk["responseId"])
            if isinstance(chunk.get("usageMetadata"), dict):
                usage = _parse_gemini_usage(chunk["usageMetadata"])

            candidates = chunk.get("candidates") or []
            if not candidates:
                return out
            cand = candidates[0]
            if cand.get("finishReason"):
                raw_finish_reason = str(cand["finishReason"])

            parts = ((cand.get("content") or {}).get("parts")) or []
            for part in parts:
                if not isinstance(part, dict):
                    continue
                sig = part.get("thoughtSignature")
                if part.get("thought") is True:
                    thinking_sig = retain_thought_signature(thinking_sig, sig)
                    delta_th = str(part.get("text", ""))
                    if delta_th or sig:
                        if not thinking_open:
                            thinking_idx = next_content_idx
                            next_content_idx += 1
                            thinking_open = True
                            out.append(ThinkingStartEvent(content_index=thinking_idx))
                        if delta_th:
                            thinking_parts.append(delta_th)
                            out.append(
                                ThinkingDeltaEvent(
                                    content_index=thinking_idx or 0, delta=delta_th
                                )
                            )
                elif "text" in part:
                    close_thinking(out)
                    text_sig = retain_thought_signature(text_sig, sig)
                    delta_txt = str(part.get("text", ""))
                    if delta_txt:
                        for released in shim.feed(delta_txt):
                            if not text_open:
                                text_idx = next_content_idx
                                next_content_idx += 1
                                text_open = True
                                out.append(TextStartEvent(content_index=text_idx))
                            text_parts.append(released)
                            out.append(
                                TextDeltaEvent(content_index=text_idx or 0, delta=released)
                            )
                elif "functionCall" in part:
                    close_thinking(out)
                    close_text(out)
                    fc = part["functionCall"] or {}
                    tool_call_counter += 1
                    tc_id = str(fc.get("id") or f"gemini_call_{tool_call_counter}")
                    tc_name = str(fc.get("name") or "")
                    raw_args = fc.get("args")
                    args_err: str | None = None
                    if raw_args is None:
                        parsed_args: dict[str, Any] = {}
                    elif isinstance(raw_args, dict):
                        parsed_args = raw_args
                    else:
                        parsed_args = {}
                        args_err = f"Expected dict args from Gemini, got {type(raw_args).__name__}"
                    fc_sig = retain_thought_signature(None, sig)
                    pdata = (
                        {model.provider: {"thoughtSignature": fc_sig}} if fc_sig else None
                    )
                    c_idx = next_content_idx
                    next_content_idx += 1
                    tc_block = ToolCallBlock(
                        id=tc_id,
                        name=tc_name,
                        arguments=parsed_args,
                        arguments_error=args_err,
                        provider_data=pdata,
                    )
                    tool_calls.append(tc_block)
                    out.append(
                        ToolCallStartEvent(content_index=c_idx, id=tc_id, name=tc_name)
                    )
                    out.append(ToolCallEndEvent(content_index=c_idx, tool_call=tc_block))

            return out

        async for raw_chunk in byte_chunks:
            for sse in decoder.push(raw_chunk):
                for ev in process_frame(sse.data):
                    yield ev

        for sse in decoder.end():
            for ev in process_frame(sse.data):
                yield ev

        try:
            flushed = shim.flush_or_raise(
                has_tool_calls=bool(tool_calls),
                output_tokens=usage.output_tokens,
            )
        except RouterShimError as exc:
            err_partial = AssistantMessage(
                api=self.id,
                provider=model.provider,
                model=model.id,
                response_id=response_id,
                content=build_content(),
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

        for released in flushed:
            if not text_open:
                text_idx = next_content_idx
                next_content_idx += 1
                text_open = True
                yield TextStartEvent(content_index=text_idx)
            text_parts.append(released)
            yield TextDeltaEvent(content_index=text_idx or 0, delta=released)

        closing: list[AssistantMessageEvent] = []
        close_thinking(closing)
        close_text(closing)
        for ev in closing:
            yield ev

        if raw_finish_reason is None and compat.require_finish_reason:
            err_msg = "Incomplete Gemini SSE stream: EOF reached without finishReason"
            err_partial = AssistantMessage(
                api=self.id,
                provider=model.provider,
                model=model.id,
                response_id=response_id,
                content=build_content(),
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

        if raw_finish_reason in ("SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST"):
            err_msg = f"Gemini blocked response: {raw_finish_reason}"
            err_partial = AssistantMessage(
                api=self.id,
                provider=model.provider,
                model=model.id,
                response_id=response_id,
                content=build_content(),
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

        if tool_calls:
            stop_reason = "toolUse"
        elif raw_finish_reason == "MAX_TOKENS":
            stop_reason = "length"
        else:
            stop_reason = "stop"

        final_msg = AssistantMessage(
            api=self.id,
            provider=model.provider,
            model=model.id,
            response_id=response_id,
            content=build_content(),
            usage=usage,
            stop_reason=stop_reason,
            raw_stop_reason=raw_finish_reason,
        )
        yield StreamDoneEvent(reason=stop_reason, message=final_msg)
