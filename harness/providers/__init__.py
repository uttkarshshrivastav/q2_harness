"""Layer 1.2 LLM provider adapter box."""

from harness.providers.accumulator import PendingToolCall, ToolCallAccumulator
from harness.providers.compat import ResolvedCompat, detect_host_compat, resolve_compat
from harness.providers.provider import HttpModelProvider, classify_http_error
from harness.providers.sanitizer import sanitize_history_for_target
from harness.providers.transport import (
    HttpStatusError,
    HttpStreamExecutor,
    IncompleteStreamError,
    ProtocolParseError,
    RouterShimBuffer,
    RouterShimError,
    ServerSentEvent,
    SseDecoder,
    StreamAbortedError,
    StreamTimeoutError,
    TransportError,
)

__all__ = [
    "HttpModelProvider",
    "HttpStatusError",
    "HttpStreamExecutor",
    "IncompleteStreamError",
    "PendingToolCall",
    "ProtocolParseError",
    "ResolvedCompat",
    "RouterShimBuffer",
    "RouterShimError",
    "ServerSentEvent",
    "SseDecoder",
    "StreamAbortedError",
    "StreamTimeoutError",
    "ToolCallAccumulator",
    "TransportError",
    "classify_http_error",
    "detect_host_compat",
    "resolve_compat",
    "sanitize_history_for_target",
]
