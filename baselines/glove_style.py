"""GLOVE-style discrepancy trigger used by E00-C.

This is a principle baseline, not a reproduction of the full GLOVE system.
"""

from __future__ import annotations

from typing import Any


def should_trigger(method: str, transition: dict[str, Any] | None) -> bool:
    return bool(
        method == "glove_style"
        and transition is not None
        and transition["discrepancy"]
    )
