"""4-tier wire quirk resolution: Protocol Defaults -> Host Auto-Detect -> Route -> Model."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from harness.schemas.config import ModelSpec, ProviderRoute


class ResolvedCompat(BaseModel):
    """Concrete, non-null quirk configuration consumed inside a ProtocolAdapter."""

    supports_store: bool = False
    supports_developer_role: bool = False
    max_tokens_field: str = "max_completion_tokens"
    thinking_format: str = "openai"
    supports_usage_in_streaming: bool = True
    require_finish_reason: bool = True
    requires_non_null_assistant_content: bool = False
    requires_tools_with_tool_history: bool = False
    supports_strict_tools: bool = False
    supports_prompt_cache_key: bool = False
    allowed_reasoning_carriers: tuple[str, ...] = ("reasoning_content", "reasoning")
    supports_vision_tool_messages: bool = False
    tool_schema_sanitizer: str = "none"
    allow_missing_tool_index: bool = True
    extra: dict[str, Any] = Field(default_factory=dict)


def detect_host_compat(provider: str, base_url: str) -> dict[str, Any]:
    """Infer safe compatibility defaults from provider name and base URL."""
    url = base_url.lower()
    p = provider.lower()
    if p == "openai" or "api.openai.com" in url:
        return {
            "supports_store": True,
            "supports_developer_role": True,
            "supports_prompt_cache_key": True,
            "supports_strict_tools": True,
        }
    if p == "deepseek" or "deepseek.com" in url:
        return {
            "max_tokens_field": "max_tokens",
            "thinking_format": "deepseek",
            "allowed_reasoning_carriers": ("reasoning_content",),
        }
    if "openrouter.ai" in url or p == "openrouter":
        return {
            "thinking_format": "openrouter",
            "allowed_reasoning_carriers": ("reasoning_details", "reasoning"),
        }
    if p == "groq" or "api.groq.com" in url:
        return {
            "max_tokens_field": "max_tokens",
            "supports_store": False,
        }
    if p == "ollama" or ":11434" in url:
        return {
            "max_tokens_field": "max_tokens",
            "requires_non_null_assistant_content": True,
        }
    if p == "google" or "generativelanguage.googleapis.com" in url:
        return {
            "tool_schema_sanitizer": "gemini",
        }
    if p == "anthropic" or "api.anthropic.com" in url:
        return {
            "tool_schema_sanitizer": "anthropic",
        }
    return {}


def resolve_compat(
    route: ProviderRoute,
    model: ModelSpec,
    protocol_defaults: dict[str, Any] | None = None,
) -> ResolvedCompat:
    """Merge 4 compat tiers (later wins; None in CompatPatch inherits)."""
    merged: dict[str, Any] = {}
    if protocol_defaults:
        merged.update(protocol_defaults)
    merged.update(detect_host_compat(route.name, route.base_url))
    if route.default_compat is not None:
        merged.update(route.default_compat.model_dump(exclude_none=True))
    if model.compat is not None:
        merged.update(model.compat.model_dump(exclude_none=True))

    known_fields = set(ResolvedCompat.model_fields) - {"extra"}
    extra = {k: v for k, v in merged.items() if k not in known_fields}
    base = {k: v for k, v in merged.items() if k in known_fields}
    if isinstance(base.get("allowed_reasoning_carriers"), list):
        base["allowed_reasoning_carriers"] = tuple(base["allowed_reasoning_carriers"])
    return ResolvedCompat(**base, extra=extra)
