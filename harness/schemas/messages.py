"""Canonical Layer 1.1 IR: content blocks, messages, usage, errors, and stream events.

Zero I/O and zero imports from runtime/adapter modules.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, Field, model_validator

from harness.schemas.config import ToolDefinition


# ---------------------------------------------------------------------------
# 1. CONTENT BLOCKS
# ---------------------------------------------------------------------------


class TextBlock(BaseModel):
    type: Literal["text"] = "text"
    text: str
    provider_data: dict[str, dict[str, Any]] | None = None


class ThinkingBlock(BaseModel):
    type: Literal["thinking"] = "thinking"
    thinking: str = ""
    signature: str | None = None
    redacted: bool = False
    provider_data: dict[str, dict[str, Any]] | None = None


class ImageBlock(BaseModel):
    type: Literal["image"] = "image"
    data: str
    mime_type: str


class ToolCallBlock(BaseModel):
    type: Literal["toolCall"] = "toolCall"
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    arguments_error: str | None = None
    provider_data: dict[str, dict[str, Any]] | None = None


AssistantContent = Annotated[
    Union[TextBlock, ThinkingBlock, ToolCallBlock],
    Field(discriminator="type"),
]
UserOrToolContent = Annotated[
    Union[TextBlock, ImageBlock],
    Field(discriminator="type"),
]


# ---------------------------------------------------------------------------
# 2. USAGE & CANONICAL ERRORS
# ---------------------------------------------------------------------------


class CostBreakdown(BaseModel):
    input: float = 0.0
    output: float = 0.0
    cache_read: float = 0.0
    cache_write: float = 0.0
    total: float = 0.0
    total_from_provider: bool = False


class Usage(BaseModel):
    """Non-overlapping token breakdown invariant:
    non_cached_input + cache_read + cache_write == input_tokens.
    """

    non_cached_input: int = Field(default=0, ge=0)
    cache_read: int = Field(default=0, ge=0)
    cache_write: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    reasoning_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    cost: CostBreakdown = Field(default_factory=CostBreakdown)

    @model_validator(mode="after")
    def enforce_invariants(self) -> Usage:
        cached_total = self.cache_read + self.cache_write
        component_sum = self.non_cached_input + cached_total
        if self.input_tokens == 0 and component_sum > 0:
            self.input_tokens = component_sum
        elif self.non_cached_input == 0 and self.input_tokens >= cached_total:
            self.non_cached_input = self.input_tokens - cached_total
        elif self.non_cached_input > 0 and self.input_tokens > 0 and component_sum != self.input_tokens:
            raise ValueError(
                f"Usage invariant violated: non_cached_input({self.non_cached_input}) + "
                f"cache_read({self.cache_read}) + cache_write({self.cache_write}) != "
                f"input_tokens({self.input_tokens})"
            )
        if self.input_tokens < cached_total:
            raise ValueError(
                f"Usage invariant violated: input_tokens({self.input_tokens}) < "
                f"cache_read({self.cache_read}) + cache_write({self.cache_write})"
            )
        if self.total_tokens == 0:
            self.total_tokens = self.input_tokens + self.output_tokens
        return self


ErrorCategory = Literal[
    "authentication",
    "rate_limit",
    "quota_exceeded",
    "context_overflow",
    "payload_too_large",
    "content_policy",
    "invalid_request",
    "server_error",
    "transport",
    "unknown",
]


class AIErrorInfo(BaseModel):
    category: ErrorCategory
    message: str
    status: int | None = Field(default=None, ge=100, le=599)
    retryable: bool = False
    retry_after_ms: int | None = Field(default=None, ge=0)
    raw_body: str | None = None


# ---------------------------------------------------------------------------
# 3. CANONICAL MESSAGES (Discriminated Union by `role`)
# ---------------------------------------------------------------------------

StopReason = Literal["pending", "stop", "length", "toolUse", "error", "aborted"]


class SystemMessage(BaseModel):
    role: Literal["system"] = "system"
    content: str
    sections: dict[str, str | None] | None = None
    tools_added: list[dict[str, Any]] | None = None
    tools_removed: list[str] | None = None
    timestamp: int = 0


class UserMessage(BaseModel):
    role: Literal["user"] = "user"
    content: Union[str, list[UserOrToolContent]]
    timestamp: int = 0


class AssistantMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: list[AssistantContent] = Field(default_factory=list)
    api: str
    provider: str
    model: str
    response_id: str | None = None
    usage: Usage = Field(default_factory=Usage)
    stop_reason: StopReason = "pending"
    error_message: str | None = None
    raw_stop_reason: str | None = None
    timestamp: int = 0
    duration_ms: int | None = None


class ToolResultMessage(BaseModel):
    role: Literal["toolResult"] = "toolResult"
    tool_call_id: str
    tool_name: str
    content: list[UserOrToolContent]
    details: Any = None  # UI/logs only; excluded by outbound adapters
    is_error: bool = False
    timestamp: int = 0
    duration_ms: int | None = None


Message = Annotated[
    Union[SystemMessage, UserMessage, AssistantMessage, ToolResultMessage],
    Field(discriminator="role"),
]


class Context(BaseModel):
    """Canonical LLM request container passed into ModelProvider."""

    system_prompt: str = ""
    messages: list[Message] = Field(default_factory=list)
    tools: list[ToolDefinition] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 4. CANONICAL STREAM EVENTS (Discriminated Union by `type`)
# ---------------------------------------------------------------------------


class StreamStartEvent(BaseModel):
    type: Literal["start"] = "start"
    partial: AssistantMessage | None = None


class TextStartEvent(BaseModel):
    type: Literal["text_start"] = "text_start"
    content_index: int = 0


class TextDeltaEvent(BaseModel):
    type: Literal["text_delta"] = "text_delta"
    content_index: int = 0
    delta: str


class TextEndEvent(BaseModel):
    type: Literal["text_end"] = "text_end"
    content_index: int = 0
    content: TextBlock | None = None


class ThinkingStartEvent(BaseModel):
    type: Literal["thinking_start"] = "thinking_start"
    content_index: int = 0


class ThinkingDeltaEvent(BaseModel):
    type: Literal["thinking_delta"] = "thinking_delta"
    content_index: int = 0
    delta: str


class ThinkingEndEvent(BaseModel):
    type: Literal["thinking_end"] = "thinking_end"
    content_index: int = 0
    content: ThinkingBlock | None = None


class ToolCallStartEvent(BaseModel):
    type: Literal["toolcall_start"] = "toolcall_start"
    content_index: int = 0
    id: str = ""
    name: str = ""


class ToolCallDeltaEvent(BaseModel):
    type: Literal["toolcall_delta"] = "toolcall_delta"
    content_index: int = 0
    delta: str


class ToolCallEndEvent(BaseModel):
    type: Literal["toolcall_end"] = "toolcall_end"
    content_index: int = 0
    tool_call: ToolCallBlock


class StreamDoneEvent(BaseModel):
    type: Literal["done"] = "done"
    reason: Literal["stop", "length", "toolUse"]
    message: AssistantMessage


class StreamErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    reason: Literal["error", "aborted"] = "error"
    error: AIErrorInfo
    partial: AssistantMessage | None = None


AssistantMessageEvent = Annotated[
    Union[
        StreamStartEvent,
        TextStartEvent,
        TextDeltaEvent,
        TextEndEvent,
        ThinkingStartEvent,
        ThinkingDeltaEvent,
        ThinkingEndEvent,
        ToolCallStartEvent,
        ToolCallDeltaEvent,
        ToolCallEndEvent,
        StreamDoneEvent,
        StreamErrorEvent,
    ],
    Field(discriminator="type"),
]
