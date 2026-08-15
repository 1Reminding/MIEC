"""Fixed-schema prompt-visible route summaries for E02-A.

Full transition trajectories remain in raw route-result logs. This module
exposes only one constant-field semantic summary to the policy.
"""

from __future__ import annotations

import hashlib
from typing import Any

from agentmemory.envs.evidence_serializer import canonical_json
from agentmemory.envs.frozenlake_drift import RouteResult


COMPACT_FIELDS = (
    "schema_version",
    "evidence_format",
    "map_id",
    "regime",
    "route_id",
    "critical_transition_outcome",
    "terminal_success",
    "path_length",
    "cost",
    "utility",
    "evidence_id",
)


def serialize_compact_route_evidence(
    map_id: str,
    route_result: RouteResult | dict[str, Any],
) -> dict[str, Any]:
    """Return a fixed-field route summary without transition-list leakage."""

    result = (
        route_result.to_dict()
        if isinstance(route_result, RouteResult)
        else route_result
    )
    critical = result.get("critical_observation")
    if critical is None:
        raise ValueError("route result lacks a critical transition observation")
    payload: dict[str, Any] = {
        "schema_version": 1,
        "evidence_format": "compact_route_summary",
        "map_id": map_id,
        "regime": "target",
        "route_id": result["route_id"],
        "critical_transition_outcome": critical["observed_outcome"],
        "terminal_success": bool(result["success"]),
        "path_length": int(result["path_length"]),
        "cost": float(result["cost"]),
        "utility": float(result["utility"]),
    }
    digest = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    payload["evidence_id"] = f"compact-route-{digest[:16]}"
    return payload


def validate_compact_evidence(evidence: dict[str, Any]) -> None:
    """Enforce the frozen E02-A policy-visible schema."""

    if tuple(evidence) != COMPACT_FIELDS:
        raise ValueError("compact evidence fields differ from frozen schema")
    rendered = canonical_json(evidence)
    forbidden = (
        "trajectory",
        "transitions",
        "off_support",
        "drift",
        "discrepancy",
        "source_predicted",
        "revocation",
    )
    leaked = [label for label in forbidden if label in rendered]
    if leaked:
        raise ValueError(f"compact evidence leaks forbidden fields: {leaked}")
