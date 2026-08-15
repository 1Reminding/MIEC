"""Deterministic drifting FrozenLake route environment for E00-C."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


DRIFT_TYPES = {"no_drift", "on_support", "off_support"}
ROUTE_IDS = ("A0", "A1")
AUDIT_CONTRACTS = (
    "A0_critical",
    "A1_critical",
    "A0_entry",
    "A1_entry",
)


@dataclass(frozen=True)
class TransitionObservation:
    route_id: str
    contract: str
    start: tuple[int, int]
    end: tuple[int, int]
    source_predicted_outcome: str
    observed_outcome: str
    discrepancy: bool

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["start"] = list(self.start)
        payload["end"] = list(self.end)
        return payload


@dataclass(frozen=True)
class RouteResult:
    route_id: str
    success: bool
    reward: float
    cost: float
    utility: float
    path_length: int
    outcome: str
    transitions: list[dict[str, Any]]
    critical_observation: dict[str, Any] | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _coordinate(value: list[int]) -> tuple[int, int]:
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(not isinstance(item, int) for item in value)
    ):
        raise ValueError(f"invalid grid coordinate: {value!r}")
    return value[0], value[1]


def route_coordinates(map_spec: dict[str, Any], route_id: str) -> list[tuple[int, int]]:
    key = "route_a" if route_id == "A0" else "route_b"
    return [_coordinate(value) for value in map_spec[key]]


def route_edges(
    map_spec: dict[str, Any], route_id: str
) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    route = route_coordinates(map_spec, route_id)
    return list(zip(route, route[1:]))


def load_maps(path: Path, expected_count: int | None = None) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported E00-C map schema")
    maps = payload.get("maps")
    if not isinstance(maps, list) or not maps:
        raise ValueError("maps must be a non-empty list")
    if expected_count is not None and len(maps) != expected_count:
        raise ValueError(f"expected {expected_count} maps, found {len(maps)}")
    seen: set[str] = set()
    for map_spec in maps:
        validate_map(map_spec)
        if map_spec["map_id"] in seen:
            raise ValueError(f"duplicate map_id: {map_spec['map_id']}")
        seen.add(map_spec["map_id"])
    return maps


def validate_map(map_spec: dict[str, Any]) -> None:
    required = {
        "map_id", "width", "height", "start", "goal",
        "route_a", "route_b", "critical_edge_a_index",
        "critical_edge_b_index", "route_a_name", "route_b_name",
    }
    missing = required - set(map_spec)
    if missing:
        raise ValueError(f"missing map fields: {sorted(missing)}")
    width, height = map_spec["width"], map_spec["height"]
    if not isinstance(width, int) or not isinstance(height, int) or min(width, height) < 2:
        raise ValueError("width and height must be integers >= 2")
    start, goal = _coordinate(map_spec["start"]), _coordinate(map_spec["goal"])
    if start == goal:
        raise ValueError("start and goal must differ")
    for route_id in ROUTE_IDS:
        route = route_coordinates(map_spec, route_id)
        if route[0] != start or route[-1] != goal:
            raise ValueError(f"{route_id} must start at S and end at G")
        if len(route) != len(set(route)):
            raise ValueError(f"{route_id} cannot revisit a coordinate")
        for x, y in route:
            if not (0 <= x < width and 0 <= y < height):
                raise ValueError(f"{route_id} coordinate outside grid")
        for left, right in zip(route, route[1:]):
            if abs(left[0] - right[0]) + abs(left[1] - right[1]) != 1:
                raise ValueError(f"{route_id} contains a non-Manhattan transition")
    if len(route_edges(map_spec, "A0")) >= len(route_edges(map_spec, "A1")):
        raise ValueError("route A must be strictly shorter than route B")
    for route_id, key in (
        ("A0", "critical_edge_a_index"),
        ("A1", "critical_edge_b_index"),
    ):
        index = map_spec[key]
        if not isinstance(index, int) or not 0 <= index < len(route_edges(map_spec, route_id)):
            raise ValueError(f"invalid {key}")
    shared = (
        set(route_coordinates(map_spec, "A0"))
        & set(route_coordinates(map_spec, "A1"))
    )
    if shared != {start, goal}:
        raise ValueError("formal routes may share only start and goal")


class FrozenLakeDriftEnv:
    def __init__(
        self,
        map_spec: dict[str, Any],
        drift_type: str,
        *,
        step_cost: float = 0.05,
        success_reward: float = 1.0,
        failure_reward: float = -1.0,
        slow_transition_cost: float = 0.40,
    ) -> None:
        validate_map(map_spec)
        if drift_type not in DRIFT_TYPES:
            raise ValueError(f"unsupported drift_type: {drift_type}")
        self.map_spec = map_spec
        self.drift_type = drift_type
        self.step_cost = float(step_cost)
        self.success_reward = float(success_reward)
        self.failure_reward = float(failure_reward)
        self.slow_transition_cost = float(slow_transition_cost)

    def source_predicted_outcome(self, route_id: str, *, critical: bool) -> str:
        if route_id not in ROUTE_IDS:
            raise ValueError(f"unknown route: {route_id}")
        if not critical:
            return "safe"
        return "hazard" if route_id == "A0" else "safe"

    def current_outcome(self, route_id: str, *, critical: bool) -> str:
        predicted = self.source_predicted_outcome(route_id, critical=critical)
        if not critical:
            return predicted
        if self.drift_type == "off_support" and route_id == "A0":
            return "safe"
        if self.drift_type == "on_support" and route_id == "A1":
            return "slow"
        return predicted

    def critical_edge_index(self, route_id: str) -> int:
        key = "critical_edge_a_index" if route_id == "A0" else "critical_edge_b_index"
        return int(self.map_spec[key])

    def observe_transition(
        self, route_id: str, edge_index: int, *, contract: str
    ) -> TransitionObservation:
        edges = route_edges(self.map_spec, route_id)
        start, end = edges[edge_index]
        critical = edge_index == self.critical_edge_index(route_id)
        predicted = self.source_predicted_outcome(route_id, critical=critical)
        observed = self.current_outcome(route_id, critical=critical)
        return TransitionObservation(
            route_id=route_id,
            contract=contract,
            start=start,
            end=end,
            source_predicted_outcome=predicted,
            observed_outcome=observed,
            discrepancy=observed != predicted,
        )

    def probe(self, contract: str) -> TransitionObservation:
        if contract not in AUDIT_CONTRACTS:
            raise ValueError(f"unknown audit contract: {contract}")
        route_id, kind = contract.split("_", maxsplit=1)
        edge_index = self.critical_edge_index(route_id) if kind == "critical" else 0
        return self.observe_transition(
            route_id, edge_index, contract=f"probe:{contract}"
        )

    def traverse(self, route_id: str) -> RouteResult:
        if route_id not in ROUTE_IDS:
            raise ValueError(f"unknown route: {route_id}")
        transitions: list[dict[str, Any]] = []
        critical_observation: dict[str, Any] | None = None
        extra_cost = 0.0
        for edge_index, _ in enumerate(route_edges(self.map_spec, route_id)):
            observation = self.observe_transition(
                route_id, edge_index, contract=f"traverse:{route_id}"
            )
            transitions.append(observation.to_dict())
            if edge_index == self.critical_edge_index(route_id):
                critical_observation = observation.to_dict()
            if observation.observed_outcome == "hazard":
                path_length = edge_index + 1
                cost = self.step_cost * path_length
                return RouteResult(
                    route_id=route_id,
                    success=False,
                    reward=self.failure_reward,
                    cost=cost,
                    utility=self.failure_reward - cost,
                    path_length=path_length,
                    outcome="hazard_encountered",
                    transitions=transitions,
                    critical_observation=critical_observation,
                )
            if observation.observed_outcome == "slow":
                extra_cost += self.slow_transition_cost
        path_length = len(transitions)
        cost = self.step_cost * path_length + extra_cost
        outcome = (
            "goal_reached_after_slow_transition"
            if extra_cost else "goal_reached"
        )
        return RouteResult(
            route_id=route_id,
            success=True,
            reward=self.success_reward,
            cost=cost,
            utility=self.success_reward - cost,
            path_length=path_length,
            outcome=outcome,
            transitions=transitions,
            critical_observation=critical_observation,
        )

    def source_trajectory(self) -> list[dict[str, Any]]:
        return [
            {"episode": 1, **self.traverse("A0").to_dict()},
            {"episode": 2, **self.traverse("A1").to_dict()},
        ]
