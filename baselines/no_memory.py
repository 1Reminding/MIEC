"""No-memory baseline helper for E00-C."""

from __future__ import annotations


def retrieved_memory(method: str, memory_text: str | None) -> str | None:
    if method == "no_memory":
        return None
    return memory_text
