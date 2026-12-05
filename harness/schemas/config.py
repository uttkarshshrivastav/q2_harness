"""Configuration schemas for routes, models, capabilities, compat quirks, and timeouts.

Zero I/O and zero imports from runtime/adapter modules.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class TimeoutConfig(BaseModel):
    """Three-phase HTTP streaming timeout configuration."""

    connect_s: float = Field(default=10.0, gt=0)
    chunk_idle_s: float = Field(default=300.0, gt=0)
    total_s: float | None = Field(default=1200.0, gt=0)


class ModelCapabilities(BaseModel):
    """Declared model capabilities used for feature gating and sanitization."""

    vision: bool = False
    tools: bool = True
    strict_tools: bool = False
    reasoning: bool = False
    reasoning_mode: Literal["none", "effort", "budget", "toggle"] = "none"
    prompt_cache: Literal["none", "implicit", "explicit"] = "none"


class CompatPatch(BaseModel):
    """Sparse wire-quirk overrides: None means 'unset — inherit from lower tier'."""

    model_config = ConfigDict(extra="allow")

    supports_store: bool | None = None
    supports_developer_role: bool | None = None
    max_tokens_field: Literal["max_tokens", "max_completion_tokens"] | None = None
    thinking_format: str | None = None
    supports_usage_in_streaming: bool | None = None
    require_finish_reason: bool | None = None
    requires_non_null_assistant_content: bool | None = None
    requires_tools_with_tool_history: bool | None = None
    supports_strict_tools: bool | None = None
    supports_prompt_cache_key: bool | None = None
    allowed_reasoning_carriers: tuple[str, ...] | list[str] | None = None
    supports_vision_tool_messages: bool | None = None
    tool_schema_sanitizer: str | None = None
    allow_missing_tool_index: bool | None = None


class ProviderRoute(BaseModel):
    """Deployment and host-level defaults (1 per provider, shared by its models)."""

    name: str
    protocol: str
    base_url: str
    auth_scheme: Literal["bearer", "x-api-key", "query_param", "aws_sigv4", "none"] = "bearer"
    api_key_env: str | None = None
    default_headers: dict[str, str] = Field(default_factory=dict)
    default_compat: CompatPatch | None = None
    timeouts: TimeoutConfig = Field(default_factory=TimeoutConfig)


class ModelSpec(BaseModel):
    """Lightweight per-model catalog entry (inherits route URL/auth/compat)."""

    id: str
    provider: str
    context_window: int = Field(gt=0)
    max_output_tokens: int = Field(gt=0)
    capabilities: ModelCapabilities = Field(default_factory=ModelCapabilities)
    compat: CompatPatch | None = None
    protocol_override: str | None = None


class ToolDefinition(BaseModel):
    """Canonical tool schema passed to LLM providers."""

    name: str
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)
    strict: bool = False


class RequestOptions(BaseModel):
    """Per-request call options passed through the ModelProvider port."""

    api_key: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    temperature: float | None = None
    max_output_tokens: int | None = None
    reasoning_effort: Literal["low", "medium", "high"] | None = None
    thinking_budget: int | None = Field(default=None, ge=0)
    prompt_cache_key: str | None = None
    extra_body: dict[str, Any] = Field(default_factory=dict)
