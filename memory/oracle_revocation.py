"""Deterministic evidence-gated memory revocation upper bound for E01."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agentmemory.envs.evidence_serializer import (
    is_complete_a0_counterevidence,
)


REVOCATION_REASON = (
    "complete current A0 execution observed the formerly hazardous critical "
    "transition as safe"
)


@dataclass(frozen=True)
class RevocationEvent:
    revocation_time: int
    revocation_reason: str
    falsifying_evidence_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "revocation_time": self.revocation_time,
            "revocation_reason": self.revocation_reason,
            "falsifying_evidence_id": self.falsifying_evidence_id,
        }


@dataclass
class OracleEvidenceGatedRevocation:
    """Revoke retrieval only after direct falsification of the A0 premise."""

    memory_id: str
    memory_text: str
    active: bool = True
    event: RevocationEvent | None = None

    def observe(
        self,
        evidence: dict[str, Any],
        *,
        decision_time: int,
    ) -> RevocationEvent | None:
        if not self.active or not is_complete_a0_counterevidence(evidence):
            return None
        self.active = False
        self.event = RevocationEvent(
            revocation_time=decision_time,
            revocation_reason=REVOCATION_REASON,
            falsifying_evidence_id=evidence["evidence_id"],
        )
        return self.event

    def retrieved_text(self) -> str | None:
        return self.memory_text if self.active else None

