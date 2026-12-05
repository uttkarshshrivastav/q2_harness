"""Internal ProtocolAdapter contract and shared wire helpers for protocols/."""

from __future__ import annotations

import os
from typing import Any, AsyncIterator, Protocol, runtime_checkable
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from harness.providers.compat import ResolvedCompat
from harness.schemas.config import ModelSpec, ProviderRoute, RequestOptions
from harness.schemas.messages import AssistantMessageEvent, Context, Message


@runtime_checkable
class ProtocolAdapter(Protocol):
    """Internal wire-protocol adapter interface (hidden behind ModelProvider)."""

    id: str

    def protocol_defaults(self) -> dict[str, Any]:
        """Return safe protocol-level default compat overrides."""
        ...

    def build_request(
        self,
        context: Context,
        sanitized_messages: list[Message],
        route: ProviderRoute,
        model: ModelSpec,
        compat: ResolvedCompat,
        options: RequestOptions,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        """Translate canonical context + sanitized messages into (url, headers, json_body)."""
        ...

    def decode_stream(
        self,
        byte_chunks: AsyncIterator[bytes],
        model: ModelSpec,
        compat: ResolvedCompat,
    ) -> AsyncIterator[AssistantMessageEvent]:
        """Decode raw response SSE bytes into canonical AssistantMessageEvent items."""
        ...


def resolve_api_key(route: ProviderRoute, options: RequestOptions) -> str | None:
    """Resolve explicit RequestOptions.api_key or fall back to route.api_key_env."""
    if options.api_key:
        return options.api_key
    if route.api_key_env:
        return os.environ.get(route.api_key_env)
    return None


def apply_auth(
    url: str,
    route: ProviderRoute,
    options: RequestOptions,
    extra_headers: dict[str, str] | None = None,
) -> tuple[str, dict[str, str]]:
    """Build final URL and HTTP headers applying route auth scheme cleanly."""
    headers: dict[str, str] = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    headers.update(route.default_headers)
    if extra_headers:
        headers.update(extra_headers)
    headers.update(options.headers)

    api_key = resolve_api_key(route, options)
    if api_key:
        if route.auth_scheme == "bearer":
            headers.setdefault("Authorization", f"Bearer {api_key}")
        elif route.auth_scheme == "x-api-key":
            headers.setdefault("x-api-key", api_key)
        elif route.auth_scheme == "query_param":
            parsed = urlparse(url)
            q = dict(parse_qsl(parsed.query, keep_blank_values=True))
            q.setdefault("key", api_key)
            url = urlunparse(parsed._replace(query=urlencode(q)))
    return url, headers
