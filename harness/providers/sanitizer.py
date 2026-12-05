"""Stateless cross-model history sanitizer executed before outbound lowering."""

from __future__ import annotations

import re
from typing import Any

from harness.schemas.config import ModelSpec, ProviderRoute
from harness.schemas.messages import (
    Message,
    TextBlock,
    ToolResultMessage,
)

_SAFE_TOOL_ID_RE = re.compile(r"[^a-zA-Z0-9_-]")


def _downgrade_images(content: list[Any], placeholder: str) -> list[Any]:
    return [part if part.type == "text" else TextBlock(text=placeholder) for part in content]


def sanitize_history_for_target(
    messages: list[Message],
    target_route: ProviderRoute,
    target_model: ModelSpec,
) -> list[Message]:
    """Prepare canonical history for target (route, model) before ProtocolAdapter.build_request().

    Enforces:
    - is_same_model gate: drops foreign ThinkingBlocks and strips provider_data on model switch.
    - Tool call ID normalization and matching ToolResultMessage remapping on model switch.
    - Image downgrading when target_model lacks vision capability.
    - Dropping errored/aborted assistant turns and closing orphaned tool calls.
    """
    target_protocol = target_model.protocol_override or target_route.protocol
    id_remap: dict[str, str] = {}
    used_remapped_ids: set[str] = set()
    cleaned: list[Message] = []
    pending_calls: list[Any] = []
    answered_ids: set[str] = set()

    def close_orphans() -> None:
        nonlocal pending_calls, answered_ids
        for tc in pending_calls:
            if tc.id not in answered_ids:
                cleaned.append(
                    ToolResultMessage(
                        tool_call_id=tc.id,
                        tool_name=tc.name,
                        content=[TextBlock(text="No result provided")],
                        is_error=True,
                    )
                )
        pending_calls = []
        answered_ids = set()

    def normalize_id(raw_id: str) -> str:
        if raw_id in id_remap:
            return id_remap[raw_id]
        safe = _SAFE_TOOL_ID_RE.sub("_", raw_id)[:64] or "tool_0"
        candidate = safe
        counter = 1
        while candidate in used_remapped_ids and candidate != raw_id:
            suffix = f"_{counter}"
            candidate = f"{safe[: 64 - len(suffix)]}{suffix}"
            counter += 1
        used_remapped_ids.add(candidate)
        if candidate != raw_id:
            id_remap[raw_id] = candidate
        return candidate

    for msg in messages:
        if msg.role == "assistant":
            close_orphans()
            if msg.stop_reason in ("error", "aborted"):
                continue
            same_model = (
                msg.provider == target_model.provider
                and msg.api == target_protocol
                and msg.model == target_model.id
            )
            new_blocks: list[Any] = []
            for block in msg.content:
                if block.type == "thinking" and not same_model:
                    continue
                if block.type == "toolCall":
                    new_id = block.id if same_model else normalize_id(block.id)
                    updated_call = block.model_copy(
                        update={
                            "id": new_id,
                            "provider_data": block.provider_data if same_model else None,
                        }
                    )
                    new_blocks.append(updated_call)
                    pending_calls.append(updated_call)
                else:
                    new_blocks.append(
                        block.model_copy(
                            update={
                                "provider_data": block.provider_data if same_model else None,
                            }
                        )
                    )
            cleaned.append(msg.model_copy(update={"content": new_blocks}))
        elif msg.role == "toolResult":
            remapped_id = id_remap.get(msg.tool_call_id, msg.tool_call_id)
            answered_ids.add(remapped_id)
            if not target_model.capabilities.vision:
                parts = _downgrade_images(
                    msg.content, "(tool image omitted: model lacks vision)"
                )
                cleaned.append(
                    msg.model_copy(update={"tool_call_id": remapped_id, "content": parts})
                )
            else:
                cleaned.append(msg.model_copy(update={"tool_call_id": remapped_id}))
        elif msg.role == "user":
            close_orphans()
            if not target_model.capabilities.vision and isinstance(msg.content, list):
                cleaned.append(
                    msg.model_copy(
                        update={
                            "content": _downgrade_images(
                                msg.content, "(image omitted: model lacks vision)"
                            )
                        }
                    )
                )
            else:
                cleaned.append(msg)
        else:
            cleaned.append(msg)

    close_orphans()
    return cleaned
