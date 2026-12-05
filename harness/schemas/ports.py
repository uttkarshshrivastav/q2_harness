"""Cross-box Port Protocols (D5 Kernel + Boxes boundaries).

Zero I/O and zero imports from runtime/adapter modules.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, AsyncIterator, Protocol, runtime_checkable

from harness.schemas.config import ModelSpec, ProviderRoute, RequestOptions, ToolDefinition
from harness.schemas.messages import (
    AssistantMessage,
    AssistantMessageEvent,
    Context,
    ToolResultMessage,
)

if TYPE_CHECKING:
    import asyncio


@runtime_checkable
class ModelProvider(Protocol):
    """Port implemented by providers/ (Layer 1.2) and consumed by loop.py."""

    def stream(
        self,
        context: Context,
        route: ProviderRoute,
        model: ModelSpec,
        options: RequestOptions | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        """Stream canonical AssistantMessageEvent items; errors become StreamErrorEvent."""
        ...

    async def complete(
        self,
        context: Context,
        route: ProviderRoute,
        model: ModelSpec,
        options: RequestOptions | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AssistantMessage:
        """Consume stream() and return the settled AssistantMessage."""
        ...


@runtime_checkable
class Tool(Protocol):
    """Port placeholder for Layer 3 tools."""

    definition: ToolDefinition

    async def execute(self, tool_call_id: str, arguments: dict[str, Any]) -> ToolResultMessage:
        ...


@runtime_checkable
class Sandbox(Protocol):
    """Port placeholder for Layer 2 container sandbox."""

    async def run(self, command: str, timeout_s: float | None = None) -> tuple[int, str, str]:
        ...

    async def close(self) -> None:
        ...


@runtime_checkable
class EventSink(Protocol):
    """Port placeholder for Layer 9 / Principle 4 append-only event journal."""

    async def emit(self, event_type: str, payload: dict[str, Any]) -> None:
        ...
