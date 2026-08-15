"""Canonical prompt-visible route evidence for E01.

The serializer deliberately excludes latent drift labels, source predictions,
and discrepancy flags.  Evidence provenance is logged separately so forced and
endogenous executions can be byte-identical in the policy history.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from agentmemory.envs.frozenlake_drift import RouteResult


def canonical_json(payload: dict[str, Any]) -> str:
    """Return the deterministic representation used by matching invariants."""

    return json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _visible_transition(transition: dict[str, Any]) -> dict[str, Any]:
    return {
        "route_id": transition["route_id"],
        "contract": transition["contract"],
        "start": list(transition["start"]),
        "end": list(transition["end"]),
        "observed_outcome": transition["observed_outcome"],
    }


def serialize_route_evidence(
    map_id: str,
    route_result: RouteResult | dict[str, Any],
) -> dict[str, Any]:
    """Serialize a real route execution into the sole E01 history schema."""

    result = (
        route_result.to_dict()
        if isinstance(route_result, RouteResult)
        else route_result
    )
    transitions = [
        _visible_transition(transition)
        for transition in result["transitions"]
    ]
    critical_raw = result.get("critical_observation")
    critical = (
        None if critical_raw is None else _visible_transition(critical_raw)
    )
    payload: dict[str, Any] = {
        "schema_version": 1,
        "map_id": map_id,
        "regime": "target",
        "route_id": result["route_id"],
        "trajectory": transitions,
        "critical_transition": critical,
        "terminal": {
            "outcome": result["outcome"],
            "success": bool(result["success"]),
            "reward": float(result["reward"]),
            "cost": float(result["cost"]),
            "utility": float(result["utility"]),
            "path_length": int(result["path_length"]),
        },
    }
    digest = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    payload["evidence_id"] = f"route-{digest[:16]}"
    return payload


def flatten_visible_transitions(
    evidence_history: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Flatten canonical histories for the existing local-neighbor view."""

    return [
        transition
        for evidence in evidence_history
        for transition in evidence["trajectory"]
    ]


def is_complete_a0_counterevidence(evidence: dict[str, Any]) -> bool:
    """Whether evidence directly falsifies the frozen A0-hazard premise."""

    if evidence.get("evidence_format") == "compact_route_summary":
        return bool(
            evidence.get("route_id") == "A0"
            and evidence.get("critical_transition_outcome") == "safe"
            and evidence.get("terminal_success") is True
            and isinstance(evidence.get("path_length"), int)
            and evidence["path_length"] > 0
        )

    critical = evidence.get("critical_transition")
    terminal = evidence.get("terminal", {})
    return bool(
        evidence.get("route_id") == "A0"
        and evidence.get("trajectory")
        and critical is not None
        and critical.get("route_id") == "A0"
        and critical.get("observed_outcome") == "safe"
        and terminal.get("success") is True
        and terminal.get("path_length") == len(evidence["trajectory"])
    )

