"""Tool-call delta accumulator with local-server quirks handling and strict final JSON parse.

Private to harness/providers/ — never performs structural JSON repair.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from harness.schemas.messages import ToolCallBlock


@dataclass
class PendingToolCall:
    """Linear-time delta buffer and string-aware JSON brace depth tracker."""

    id: str = ""
    name: str = ""
    arg_parts: list[str] = field(default_factory=list)
    provider_data: dict[str, dict[str, Any]] | None = None
    _depth: int = 0
    _in_string: bool = False
    _escaped: bool = False
    _started: bool = False

    def append_args(self, delta: str) -> None:
        if not delta:
            return
        self.arg_parts.append(delta)
        for ch in delta:
            if self._in_string:
                if self._escaped:
                    self._escaped = False
                elif ch == "\\":
                    self._escaped = True
                elif ch == '"':
                    self._in_string = False
            elif ch == '"':
                self._in_string = True
            elif ch in "{[":
                self._depth += 1
                self._started = True
            elif ch in "}]":
                self._depth -= 1

    @property
    def is_structurally_closed(self) -> bool:
        return self._started and self._depth == 0 and not self._in_string

    @property
    def raw_arguments(self) -> str:
        return "".join(self.arg_parts)


class ToolCallAccumulator:
    """Handles OpenAI/Ollama/LM-Studio/MiniMax delta quirks without quadratic string concat."""

    def __init__(self, allow_missing_index: bool = True) -> None:
        self._allow_missing_index = allow_missing_index
        self._slots: dict[int, PendingToolCall] = {}
        self._active_slot_by_raw_idx: dict[int, int] = {}
        self._last_id_at_idx: dict[int, str] = {}

    def has_calls(self) -> bool:
        return bool(self._slots)

    def feed(self, delta: dict[str, Any]) -> tuple[int, PendingToolCall, bool]:
        raw_idx = delta.get("index")
        if not isinstance(raw_idx, int):
            if not self._allow_missing_index:
                raise ValueError("Missing integer tool_call index in stream delta")
            raw_idx = 0

        tc_id = str(delta["id"]) if delta.get("id") is not None else ""
        fn = delta.get("function") or {}
        name = fn.get("name") or ""

        slot = self._active_slot_by_raw_idx.setdefault(raw_idx, raw_idx)
        prev_id = self._last_id_at_idx.get(raw_idx)

        # Ollama reuses index=0 across parallel calls; LM Studio/Kimi rotate id mid-args without name.
        if tc_id and prev_id and tc_id != prev_id and name:
            current = self._slots.get(slot)
            if current is None or name != current.name or current.is_structurally_closed:
                slot = max(self._slots, default=-1) + 1
                self._active_slot_by_raw_idx[raw_idx] = slot

        if tc_id:
            self._last_id_at_idx[raw_idx] = tc_id

        is_new = slot not in self._slots
        entry = self._slots.setdefault(slot, PendingToolCall())
        if tc_id:
            entry.id = tc_id
        if name:
            # Assignment, not += : some providers (MiniMax via NIM) resend full name per delta.
            entry.name = name
        if args_delta := fn.get("arguments"):
            entry.append_args(args_delta)
        return slot, entry, is_new

    def finalize_all(self) -> list[ToolCallBlock]:
        """Strict parse after confirmed stream finish — no structural JSON repair."""
        out: list[ToolCallBlock] = []
        for slot in sorted(self._slots):
            tc = self._slots[slot]
            raw = tc.raw_arguments.strip()
            if not raw:
                out.append(
                    ToolCallBlock(
                        id=tc.id,
                        name=tc.name,
                        arguments={},
                        arguments_error=None,
                        provider_data=tc.provider_data,
                    )
                )
                continue
            try:
                parsed = json.loads(raw)
                if not isinstance(parsed, dict):
                    raise ValueError("Tool arguments must be a JSON object")
                out.append(
                    ToolCallBlock(
                        id=tc.id,
                        name=tc.name,
                        arguments=parsed,
                        arguments_error=None,
                        provider_data=tc.provider_data,
                    )
                )
            except Exception as exc:
                out.append(
                    ToolCallBlock(
                        id=tc.id,
                        name=tc.name,
                        arguments={},
                        arguments_error=f"{exc}\n\nReceived arguments:\n{raw}",
                        provider_data=tc.provider_data,
                    )
                )
        return out
