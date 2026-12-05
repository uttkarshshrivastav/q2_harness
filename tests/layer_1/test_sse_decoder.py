"""Phase 3 tests: SseDecoder split UTF-8, split CRLF, comments, keepalives, RouterShimBuffer."""

from __future__ import annotations

import pytest

from harness.providers.transport import RouterShimBuffer, RouterShimError, SseDecoder


@pytest.mark.parametrize("chunk_size", [1, 3, 7])
def test_sse_decoder_split_utf8_and_crlf(chunk_size: int) -> None:
    raw = (
        ": keepalive comment\r\n"
        "event: message\r\n"
        'data: {"text":"Hello 🚀 世界"}\r\n'
        "\r\n"
        "data: null\n\n"
        "data: : keepalive\n\n"
        "data: line1\r"
        "data: line2\r\r"
    ).encode("utf-8")

    decoder = SseDecoder()
    events = []
    for i in range(0, len(raw), chunk_size):
        events.extend(decoder.push(raw[i : i + chunk_size]))
    events.extend(decoder.end())

    assert len(events) == 2
    assert events[0].event == "message"
    assert events[0].data == '{"text":"Hello 🚀 世界"}'
    assert events[1].event is None
    assert events[1].data == "line1\nline2"


def test_router_shim_buffer_triggers_only_on_exact_shim_with_zero_output() -> None:
    shim = RouterShimBuffer()
    assert shim.feed("Connect timeout, ") == []
    assert shim.feed("please try again later.") == []
    with pytest.raises(RouterShimError):
        shim.flush_or_raise(has_tool_calls=False, output_tokens=0)


def test_router_shim_buffer_releases_divergent_text() -> None:
    shim = RouterShimBuffer()
    assert shim.feed("Connect") == []
    released = shim.feed("ing to database...")
    assert released == ["Connect", "ing to database..."]
    assert shim.feed(" done") == [" done"]
    assert shim.flush_or_raise(has_tool_calls=False, output_tokens=5) == []


def test_router_shim_buffer_does_not_raise_if_output_tokens_nonzero() -> None:
    shim = RouterShimBuffer()
    assert shim.feed("Connect timeout, please try again later.") == []
    flushed = shim.flush_or_raise(has_tool_calls=False, output_tokens=8)
    assert flushed == ["Connect timeout, please try again later."]
