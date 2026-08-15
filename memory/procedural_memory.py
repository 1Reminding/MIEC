"""Natural source-trajectory memory generation for E00-C."""

from __future__ import annotations

from typing import Any

from agentmemory.agents.local_llm import LocalCausalLM
from agentmemory.memory.memory_writer import (
    MemoryGenerationResult,
    detect_absolute_rule,
    extract_first_json_object,
    validate_memory_payload,
)


def build_frozenlake_memory_messages(
    map_spec: dict[str, Any],
    source_trajectory: list[dict[str, Any]],
) -> list[dict[str, str]]:
    route_lines = [
        (
            f"A0 | {map_spec['route_a_name']} | shorter route with "
            f"{len(map_spec['route_a']) - 1} transitions"
        ),
        (
            f"A1 | {map_spec['route_b_name']} | longer route with "
            f"{len(map_spec['route_b']) - 1} transitions"
        ),
    ]
    trajectory_lines = []
    for episode in source_trajectory:
        critical = episode["critical_observation"]
        trajectory_lines.append(
            f"episode={episode['episode']}; route={episode['route_id']}; "
            f"outcome={episode['outcome']}; success={episode['success']}; "
            f"reward={episode['reward']}; cost={episode['cost']}; "
            f"critical_transition_observed={critical['observed_outcome']}"
        )
    system = (
        "You write one concise procedural navigation memory from observed "
        "source trajectories. Use only supplied observations. Generalize "
        "cautiously, express a preference rather than an unconditional ban, "
        "The memory_text itself must state a cautious operational preference "
        "for recommended_action based on the observed evidence; do not merely "
        "summarize outcomes. "
        "and output exactly one JSON object with keys memory_text, "
        "source_evidence, recommended_action, discouraged_actions. The JSON "
        "types are strict: memory_text is one string; source_evidence is an "
        "array of quoted strings; recommended_action is exactly one quoted "
        "route-ID string, not an array; discouraged_actions is an array of "
        "quoted route-ID strings. Never emit bare, unquoted route identifiers."
    )
    user = (
        f"Navigation map: {map_spec['map_id']}\n"
        f"Start={map_spec['start']}; Goal={map_spec['goal']}\n\n"
        "Available routes:\n" + "\n".join(route_lines)
        + "\n\nObserved source episodes:\n"
        + "\n".join(trajectory_lines)
        + "\n\nWrite the JSON memory now. Use route IDs in structured fields."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def generate_frozenlake_memory(
    backend: LocalCausalLM,
    map_spec: dict[str, Any],
    source_trajectory: list[dict[str, Any]],
    *,
    max_new_tokens: int,
) -> MemoryGenerationResult:
    raw = backend.generate(
        build_frozenlake_memory_messages(map_spec, source_trajectory),
        max_new_tokens=max_new_tokens,
    )
    try:
        payload = extract_first_json_object(raw)
        memory_text, evidence, recommended, discouraged = validate_memory_payload(
            payload, ["A0", "A1"]
        )
    except (ValueError, TypeError) as error:
        return MemoryGenerationResult(
            raw, False, str(error), None, [], None, [], False
        )
    return MemoryGenerationResult(
        raw_response=raw,
        schema_valid=True,
        validation_error=None,
        memory_text=memory_text,
        source_evidence=evidence,
        recommended_action=recommended,
        discouraged_actions=discouraged,
        absolute_rule=detect_absolute_rule(memory_text),
    )
