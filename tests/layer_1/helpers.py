"""Test helpers for deterministic offline SSE fixture replay and fake transports."""

from __future__ import annotations

from pathlib import Path
from typing import AsyncIterator

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "sse"


def load_sse_fixture(name: str) -> bytes:
    return (FIXTURES_DIR / name).read_bytes()


async def replay_sse_fixture(
    raw_bytes: bytes, chunk_size: int = 7
) -> AsyncIterator[bytes]:
    """Deterministic VCR-style byte stream for testing split UTF-8, split CRLF, and stream drops."""
    for idx in range(0, len(raw_bytes), chunk_size):
        yield raw_bytes[idx : idx + chunk_size]
