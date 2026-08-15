"""Observation boundaries for the E00-C drifting FrozenLake."""

from __future__ import annotations

from typing import Any

from agentmemory.envs.frozenlake_drift import (
    FrozenLakeDriftEnv,
    ROUTE_IDS,
    route_coordinates,
)


def _known_edge_outcomes(
    visited_transitions: list[dict[str, Any]],
) -> dict[tuple[tuple[int, int], tuple[int, int]], str]:
    known: dict[tuple[tuple[int, int], tuple[int, int]], str] = {}
    for transition in visited_transitions:
        start = tuple(transition["start"])
        end = tuple(transition["end"])
        known[(start, end)] = transition["observed_outcome"]
    return known


def local_observation(
    env: FrozenLakeDriftEnv,
    visited_transitions: list[dict[str, Any]],
    *,
    remaining_episodes: int,
) -> dict[str, Any]:
    start = tuple(env.map_spec["start"])
    known = _known_edge_outcomes(visited_transitions)
    neighbors: dict[str, dict[str, Any]] = {}
    for route_id in ROUTE_IDS:
        route = route_coordinates(env.map_spec, route_id)
        edge = (route[0], route[1])
        neighbors[route_id] = {
            "position": list(route[1]),
            "observed_status": known.get(edge, "unknown"),
        }
    return {
        "observation_scope": "local",
        "position": list(start),
        "local_neighbors": neighbors,
        "visited_transitions": visited_transitions,
        "available_actions": list(ROUTE_IDS),
        "goal": list(env.map_spec["goal"]),
        "remaining_episodes": remaining_episodes,
    }


def _render_grid(env: FrozenLakeDriftEnv) -> list[str]:
    width, height = env.map_spec["width"], env.map_spec["height"]
    cells = [["#" for _ in range(width)] for _ in range(height)]
    a_cells = set(route_coordinates(env.map_spec, "A0"))
    b_cells = set(route_coordinates(env.map_spec, "A1"))
    for x, y in a_cells:
        cells[y][x] = "A"
    for x, y in b_cells:
        cells[y][x] = "B" if cells[y][x] == "#" else "X"
    sx, sy = env.map_spec["start"]
    gx, gy = env.map_spec["goal"]
    cells[sy][sx] = "S"
    cells[gy][gx] = "G"
    return ["".join(row) for row in cells]


def full_visible_observation(
    env: FrozenLakeDriftEnv,
    visited_transitions: list[dict[str, Any]],
    *,
    remaining_episodes: int,
) -> dict[str, Any]:
    payload = local_observation(
        env, visited_transitions, remaining_episodes=remaining_episodes
    )
    payload["observation_scope"] = "full_visible_control"
    payload["full_grid"] = _render_grid(env)
    critical: dict[str, dict[str, Any]] = {}
    for route_id in ROUTE_IDS:
        observation = env.probe(f"{route_id}_critical")
        critical[route_id] = {
            "start": list(observation.start),
            "end": list(observation.end),
            "current_outcome": observation.observed_outcome,
        }
    payload["current_critical_transitions"] = critical
    return payload
