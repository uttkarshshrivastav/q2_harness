"""HTTP streaming transport, incremental SSE decoder, and router timeout shim guard.

Private to harness/providers/ — never imported by harness/schemas/ or loop.py.
"""

from __future__ import annotations

import asyncio
import codecs
from dataclasses import dataclass
from typing import Any, AsyncIterator

import httpx

from harness.schemas.config import TimeoutConfig

_ROUTER_TIMEOUT_SHIM = "Connect timeout, please try again later."


# ---------------------------------------------------------------------------
# Internal Transport Exceptions (normalized to AIErrorInfo by HttpModelProvider)
# ---------------------------------------------------------------------------


class TransportError(Exception):
    """Base transport/protocol error raised inside providers/."""


class HttpStatusError(TransportError):
    """Non-2xx HTTP response from an upstream provider."""

    def __init__(self, status: int, body: str, headers: dict[str, str] | None = None) -> None:
        self.status = status
        self.body = body
        self.headers = {k.lower(): v for k, v in (headers or {}).items()}
        super().__init__(f"HTTP {status}: {body[:500]}")


class StreamTimeoutError(TransportError):
    """Connect, chunk-idle, or total-request deadline exceeded."""


class StreamAbortedError(TransportError):
    """Request aborted via cancel_event."""


class RouterShimError(TransportError):
    """Upstream proxy returned HTTP 200 with timeout sentinel text and 0 tokens."""


class IncompleteStreamError(TransportError):
    """SSE stream terminated before a valid terminal finish frame arrived."""


class ProtocolParseError(TransportError):
    """Malformed JSON or unexpected frame structure in provider SSE stream."""


# ---------------------------------------------------------------------------
# Incremental SSE Decoder
# ---------------------------------------------------------------------------


@dataclass
class ServerSentEvent:
    """Single decoded Server-Sent Event frame."""

    event: str | None
    data: str


class SseDecoder:
    """Linear-time SSE byte-stream decoder.

    Handles split multi-byte UTF-8 sequences, split LF/CRLF/CR line endings,
    SSE comment lines (`:`), multi-line `data:` fields, and known proxy keepalives.
    """

    def __init__(self) -> None:
        self._utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._pending_line = ""
        self._skip_leading_lf = False
        self._event: str | None = None
        self._data: list[str] = []

    def push(self, chunk: bytes) -> list[ServerSentEvent]:
        return self._decode_text(self._utf8.decode(chunk, final=False))

    def end(self) -> list[ServerSentEvent]:
        events = self._decode_text(self._utf8.decode(b"", final=True))
        if self._pending_line:
            ev = self._decode_line(self._pending_line)
            if ev is not None:
                events.append(ev)
            self._pending_line = ""
        self._skip_leading_lf = False
        last = self._flush()
        if last is not None:
            events.append(last)
        return events

    def _decode_text(self, text: str) -> list[ServerSentEvent]:
        events: list[ServerSentEvent] = []
        start = 1 if (self._skip_leading_lf and text.startswith("\n")) else 0
        if text:
            self._skip_leading_lf = False
        i = start
        n = len(text)
        while i < n:
            ch = text[i]
            if ch != "\r" and ch != "\n":
                i += 1
                continue
            ev = self._decode_line(self._pending_line + text[start:i])
            if ev is not None:
                events.append(ev)
            self._pending_line = ""
            if ch == "\r":
                if i + 1 == n:
                    self._skip_leading_lf = True
                elif text[i + 1] == "\n":
                    i += 1
            start = i + 1
            i += 1
        self._pending_line += text[start:]
        return events

    def _decode_line(self, line: str) -> ServerSentEvent | None:
        if line == "":
            return self._flush()
        if line.startswith(":"):
            return None  # SSE comment / keepalive
        if ":" in line:
            field_name, value = line.split(":", 1)
            if value.startswith(" "):
                value = value[1:]
        else:
            field_name, value = line, ""
        if field_name == "event":
            self._event = value
        elif field_name == "data":
            self._data.append(value)
        return None

    def _flush(self) -> ServerSentEvent | None:
        if self._event is None and not self._data:
            return None
        payload = "\n".join(self._data)
        ev_name = self._event
        self._event = None
        self._data.clear()
        if not payload or payload in ("null", ": keepalive"):
            return None
        return ServerSentEvent(event=ev_name, data=payload)


# ---------------------------------------------------------------------------
# Router Timeout Shim Buffer
# ---------------------------------------------------------------------------


class RouterShimBuffer:
    """Hold initial text while it is a prefix of a proxy HTTP-200 timeout sentinel."""

    def __init__(self) -> None:
        self._held: list[str] = []
        self._released = False

    def feed(self, text: str) -> list[str]:
        if self._released:
            return [text] if text else []
        if not text:
            return []
        self._held.append(text)
        joined = "".join(self._held).lstrip()
        if _ROUTER_TIMEOUT_SHIM.startswith(joined):
            return []  # still ambiguous — keep buffering
        self._released = True
        out = self._held[:]
        self._held.clear()
        return out

    def flush_or_raise(self, has_tool_calls: bool, output_tokens: int) -> list[str]:
        if self._released or not self._held:
            return []
        joined = "".join(self._held)
        self._held.clear()
        if joined.strip() == _ROUTER_TIMEOUT_SHIM and not has_tool_calls and output_tokens == 0:
            raise RouterShimError("Router returned HTTP 200 timeout shim")
        self._released = True
        return [joined]


# ---------------------------------------------------------------------------
# Shared HTTP Stream Executor
# ---------------------------------------------------------------------------


class HttpStreamExecutor:
    """Single shared httpx.AsyncClient pool across all ProviderRoutes (Zero-SDK)."""

    def __init__(self, client: httpx.AsyncClient | None = None) -> None:
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            http2=True,
            limits=httpx.Limits(max_connections=64),
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def stream_bytes(
        self,
        url: str,
        headers: dict[str, str],
        body: dict[str, Any],
        timeouts: TimeoutConfig,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[bytes]:
        if cancel_event is not None and cancel_event.is_set():
            raise StreamAbortedError("Aborted before request started")

        timeout = httpx.Timeout(
            connect=timeouts.connect_s,
            read=timeouts.chunk_idle_s,
            write=30.0,
            pool=10.0,
        )
        loop = asyncio.get_running_loop()
        deadline = None if timeouts.total_s is None else loop.time() + timeouts.total_s

        try:
            async with self._client.stream(
                "POST", url, headers=headers, json=body, timeout=timeout
            ) as resp:
                if resp.status_code >= 400:
                    raw = await resp.aread()
                    text = raw.decode("utf-8", errors="replace")[:4000]
                    raise HttpStatusError(
                        status=resp.status_code,
                        body=text,
                        headers=dict(resp.headers),
                    )
                it = resp.aiter_bytes()
                try:
                    while True:
                        if cancel_event is not None and cancel_event.is_set():
                            raise StreamAbortedError("Aborted by caller")
                        remaining = (
                            None if deadline is None else max(0.0, deadline - loop.time())
                        )
                        if remaining == 0.0:
                            raise StreamTimeoutError("Total request deadline exceeded")
                        try:
                            chunk = await _await_chunk_or_cancel(it, remaining, cancel_event)
                        except StopAsyncIteration:
                            break
                        yield chunk
                finally:
                    await resp.aclose()
        except (HttpStatusError, StreamTimeoutError, StreamAbortedError):
            raise
        except httpx.TimeoutException as exc:
            raise StreamTimeoutError(f"HTTP timeout: {exc}") from exc
        except httpx.HTTPError as exc:
            raise TransportError(f"HTTP transport error: {exc}") from exc


async def _await_chunk_or_cancel(
    it: AsyncIterator[bytes],
    remaining: float | None,
    cancel_event: asyncio.Event | None,
) -> bytes:
    """Await next stream chunk while respecting total deadline and immediate cancel_event."""
    if cancel_event is None:
        try:
            return await asyncio.wait_for(it.__anext__(), timeout=remaining)
        except asyncio.TimeoutError as exc:
            raise StreamTimeoutError("Total request deadline exceeded") from exc

    next_task = asyncio.create_task(it.__anext__())
    cancel_task = asyncio.create_task(cancel_event.wait())
    try:
        done, _ = await asyncio.wait(
            {next_task, cancel_task},
            timeout=remaining,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if not done:
            raise StreamTimeoutError("Total request deadline exceeded")
        if cancel_task in done and cancel_event.is_set():
            raise StreamAbortedError("Aborted by caller")
        return await next_task
    finally:
        for task in (next_task, cancel_task):
            if not task.done():
                task.cancel()
                try:
                    await task
                except BaseException:
                    pass
