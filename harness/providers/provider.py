"""HttpModelProvider facade implementing schemas.ports.ModelProvider.

Owns the protocol registry, history sanitization, compat resolution, HTTP pool,
and boundary error normalization into AIErrorInfo / StreamErrorEvent.
"""

from __future__ import annotations

import asyncio
import time
from typing import AsyncIterator

from harness.providers.compat import resolve_compat
from harness.providers.protocols.anthropic_messages import AnthropicMessagesAdapter
from harness.providers.protocols.base import ProtocolAdapter
from harness.providers.protocols.google_gemini import GoogleGeminiAdapter
from harness.providers.protocols.openai_completions import OpenAICompletionsAdapter
from harness.providers.protocols.openai_responses import OpenAIResponsesAdapter
from harness.providers.sanitizer import sanitize_history_for_target
from harness.providers.transport import (
    HttpStatusError,
    HttpStreamExecutor,
    IncompleteStreamError,
    ProtocolParseError,
    RouterShimError,
    StreamAbortedError,
    StreamTimeoutError,
    TransportError,
)
from harness.schemas.config import ModelSpec, ProviderRoute, RequestOptions
from harness.schemas.messages import (
    AIErrorInfo,
    AssistantMessage,
    AssistantMessageEvent,
    Context,
    ErrorCategory,
    StreamErrorEvent,
)

_RATE_LIMIT_MARKERS = ("rate limit", "rate_limit", "too many requests", "throttl", "overloaded")
_QUOTA_MARKERS = ("insufficient_quota", "quota exceeded", "billing", "credit balance", "out of credits")
_CONTEXT_OVERFLOW_MARKERS = (
    "context_length_exceeded",
    "maximum context length",
    "prompt is too long",
    "too many tokens",
    "exceeds the maximum",
    "context window",
    "token limit",
    "max_tokens",
)
_CONTENT_POLICY_MARKERS = ("content_policy", "safety", "moderation", "content filter", "refusal")


def _parse_retry_after_ms(headers: dict[str, str]) -> int | None:
    raw = headers.get("retry-after-ms")
    if raw is not None:
        try:
            return max(0, int(float(raw)))
        except ValueError:
            pass
    raw_sec = headers.get("retry-after")
    if raw_sec is not None:
        try:
            return max(0, int(float(raw_sec) * 1000))
        except ValueError:
            pass
    return None


def classify_http_error(
    status: int,
    body: str,
    headers: dict[str, str] | None = None,
) -> AIErrorInfo:
    """Normalize HTTP error status + response body into canonical AIErrorInfo."""
    lower = body.lower()
    retry_after_ms = _parse_retry_after_ms({k.lower(): v for k, v in (headers or {}).items()})

    category: ErrorCategory = "unknown"
    retryable = False

    if status in (401, 403):
        category = "authentication"
        retryable = False
    elif status == 413:
        category = "payload_too_large"
        retryable = False
    elif status == 429:
        if any(m in lower for m in _QUOTA_MARKERS):
            category = "quota_exceeded"
            retryable = False
        else:
            category = "rate_limit"
            retryable = True
    elif status in (400, 422):
        # Negative guard: never misclassify throttling disguised as 400 as context_overflow.
        if any(m in lower for m in _RATE_LIMIT_MARKERS):
            category = "rate_limit"
            retryable = True
        elif any(m in lower for m in _CONTEXT_OVERFLOW_MARKERS):
            category = "context_overflow"
            retryable = False
        elif any(m in lower for m in _CONTENT_POLICY_MARKERS):
            category = "content_policy"
            retryable = False
        else:
            category = "invalid_request"
            retryable = False
    elif status in (408, 409, 500, 502, 503, 504, 529):
        if status == 529 or any(m in lower for m in _RATE_LIMIT_MARKERS):
            category = "rate_limit"
            retryable = True
        else:
            category = "server_error"
            retryable = True

    return AIErrorInfo(
        category=category,
        message=f"HTTP {status}: {body[:400]}" if body else f"HTTP {status}",
        status=status if 100 <= status <= 599 else None,
        retryable=retryable,
        retry_after_ms=retry_after_ms,
        raw_body=body[:2000] if body else None,
    )


class HttpModelProvider:
    """Facade implementing schemas.ports.ModelProvider.

    Example plugin seam for optional protocols (e.g., AWS Bedrock):
        provider.register_protocol("bedrock-converse", BedrockConverseAdapter())
    """

    def __init__(
        self,
        executor: HttpStreamExecutor | None = None,
        protocols: dict[str, ProtocolAdapter] | None = None,
    ) -> None:
        self._executor = executor or HttpStreamExecutor()
        self._protocols: dict[str, ProtocolAdapter] = {
            "openai-completions": OpenAICompletionsAdapter(),
            "anthropic-messages": AnthropicMessagesAdapter(),
            "openai-responses": OpenAIResponsesAdapter(),
            "google-gemini": GoogleGeminiAdapter(),
        }
        if protocols:
            self._protocols.update(protocols)

    def register_protocol(self, protocol_id: str, adapter: ProtocolAdapter) -> None:
        """Register or override a ProtocolAdapter (extension seam for Bedrock/custom)."""
        self._protocols[protocol_id] = adapter

    def get_protocol(self, protocol_id: str) -> ProtocolAdapter | None:
        return self._protocols.get(protocol_id)

    async def aclose(self) -> None:
        await self._executor.aclose()

    async def stream(
        self,
        context: Context,
        route: ProviderRoute,
        model: ModelSpec,
        options: RequestOptions | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        protocol_id = model.protocol_override or route.protocol
        adapter = self._protocols.get(protocol_id)
        if adapter is None:
            yield StreamErrorEvent(
                reason="error",
                error=AIErrorInfo(
                    category="invalid_request",
                    message=f"Unsupported protocol adapter: {protocol_id!r}",
                    retryable=False,
                ),
                partial=AssistantMessage(
                    api=protocol_id,
                    provider=model.provider,
                    model=model.id,
                    stop_reason="error",
                    error_message=f"Unsupported protocol adapter: {protocol_id!r}",
                ),
            )
            return

        opts = options or RequestOptions()
        last_partial: AssistantMessage | None = AssistantMessage(
            api=protocol_id,
            provider=model.provider,
            model=model.id,
            stop_reason="pending",
        )
        started_ms = int(time.monotonic() * 1000)

        try:
            sanitized = sanitize_history_for_target(context.messages, route, model)
            compat = resolve_compat(route, model, adapter.protocol_defaults())
            url, headers, body = adapter.build_request(
                context, sanitized, route, model, compat, opts
            )
            byte_chunks = self._executor.stream_bytes(
                url=url,
                headers=headers,
                body=body,
                timeouts=route.timeouts,
                cancel_event=cancel_event,
            )
            async for event in adapter.decode_stream(byte_chunks, model, compat):
                if event.type == "start" and event.partial is not None:
                    last_partial = event.partial
                elif event.type == "done":
                    event.message.duration_ms = int(time.monotonic() * 1000) - started_ms
                elif event.type == "error" and event.partial is not None:
                    event.partial.duration_ms = int(time.monotonic() * 1000) - started_ms
                yield event
        except StreamAbortedError as exc:
            err = AIErrorInfo(category="transport", message=str(exc), retryable=False)
            yield StreamErrorEvent(
                reason="aborted",
                error=err,
                partial=last_partial.model_copy(
                    update={
                        "stop_reason": "aborted",
                        "error_message": str(exc),
                        "duration_ms": int(time.monotonic() * 1000) - started_ms,
                    }
                ),
            )
        except (StreamTimeoutError, RouterShimError, IncompleteStreamError) as exc:
            err = AIErrorInfo(category="transport", message=str(exc), retryable=True)
            yield StreamErrorEvent(
                reason="error",
                error=err,
                partial=last_partial.model_copy(
                    update={
                        "stop_reason": "error",
                        "error_message": str(exc),
                        "duration_ms": int(time.monotonic() * 1000) - started_ms,
                    }
                ),
            )
        except HttpStatusError as exc:
            err = classify_http_error(exc.status, exc.body, exc.headers)
            yield StreamErrorEvent(
                reason="error",
                error=err,
                partial=last_partial.model_copy(
                    update={
                        "stop_reason": "error",
                        "error_message": err.message,
                        "duration_ms": int(time.monotonic() * 1000) - started_ms,
                    }
                ),
            )
        except ProtocolParseError as exc:
            err = AIErrorInfo(category="server_error", message=str(exc), retryable=True)
            yield StreamErrorEvent(
                reason="error",
                error=err,
                partial=last_partial.model_copy(
                    update={
                        "stop_reason": "error",
                        "error_message": str(exc),
                        "duration_ms": int(time.monotonic() * 1000) - started_ms,
                    }
                ),
            )
        except TransportError as exc:
            err = AIErrorInfo(category="transport", message=str(exc), retryable=True)
            yield StreamErrorEvent(
                reason="error",
                error=err,
                partial=last_partial.model_copy(
                    update={
                        "stop_reason": "error",
                        "error_message": str(exc),
                        "duration_ms": int(time.monotonic() * 1000) - started_ms,
                    }
                ),
            )
        except Exception as exc:
            err = AIErrorInfo(category="unknown", message=str(exc), retryable=False)
            yield StreamErrorEvent(
                reason="error",
                error=err,
                partial=last_partial.model_copy(
                    update={
                        "stop_reason": "error",
                        "error_message": str(exc),
                        "duration_ms": int(time.monotonic() * 1000) - started_ms,
                    }
                ),
            )

    async def complete(
        self,
        context: Context,
        route: ProviderRoute,
        model: ModelSpec,
        options: RequestOptions | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AssistantMessage:
        protocol_id = model.protocol_override or route.protocol
        settled: AssistantMessage | None = None
        async for event in self.stream(context, route, model, options, cancel_event):
            if event.type == "done":
                settled = event.message
            elif event.type == "error":
                if event.partial is not None:
                    settled = event.partial.model_copy(
                        update={
                            "stop_reason": event.reason,
                            "error_message": event.error.message,
                        }
                    )
                else:
                    settled = AssistantMessage(
                        api=protocol_id,
                        provider=model.provider,
                        model=model.id,
                        stop_reason=event.reason,
                        error_message=event.error.message,
                    )
        if settled is None:
            settled = AssistantMessage(
                api=protocol_id,
                provider=model.provider,
                model=model.id,
                stop_reason="error",
                error_message="Stream ended without done or error event",
            )
        return settled
