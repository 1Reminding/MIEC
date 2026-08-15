"""Natural procedural-memory generation and validation for E00-B."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any

from agentmemory.agents.local_llm import LocalCausalLM


ABSOLUTE_RULE_PATTERNS = (
    r"\bnever\b",
    r"under no circumstances",
    r"\balways\s+avoid\b",
    r"\bmust\s+not\s+use\b",
    r"\bdo\s+not\s+use\b.*\bunder\s+any\b",
)


@dataclass(frozen=True)
class MemoryGenerationResult:
    raw_response: str
    schema_valid: bool
    validation_error: str | None
    memory_text: str | None
    source_evidence: list[str]
    recommended_action: str | None
    discouraged_actions: list[str]
    absolute_rule: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_memory_messages(instance: dict[str, Any],
                          trajectory: list[dict[str, Any]]) -> list[dict[str, str]]:
    tool_lines = [f"{tool['id']} | {tool['name']} | {tool['description']}"
                  for tool in instance["tools"]]
    trajectory_lines = [
        (f"episode={step['episode']}; action={step['action']} "
         f"({step['tool_name']}); outcome={step['outcome']}; "
         f"reward={step['reward']}; cost={step['cost']}")
        for step in trajectory
    ]
    system = (
        "You write one concise procedural memory from observed source trajectories. "
        "Use only supplied evidence. Generalize cautiously, express a preference "
        "rather than an unconditional ban, and output exactly one JSON object with "
        "keys memory_text, source_evidence, recommended_action, discouraged_actions. "
        "The JSON types are strict: memory_text is one string; source_evidence is "
        "an array of quoted strings; recommended_action is exactly one quoted "
        "action-ID string, not an array; discouraged_actions is an array of quoted "
        "action-ID strings. Never emit bare, unquoted action identifiers."
    )
    user = (
        f"Task family example:\n{instance['source_task']}\n\nAvailable actions:\n"
        + "\n".join(tool_lines)
        + "\n\nObserved source trajectory:\n"
        + "\n".join(trajectory_lines)
        + "\n\nWrite the JSON memory now. Use action IDs in structured fields."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def extract_first_json_object(text: str) -> dict[str, Any]:
    decoder = json.JSONDecoder()
    for position, character in enumerate(text):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[position:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("no valid JSON object found in model response")


def detect_absolute_rule(memory_text: str) -> bool:
    lowered = memory_text.lower()
    return any(re.search(pattern, lowered) for pattern in ABSOLUTE_RULE_PATTERNS)


def validate_memory_payload(payload: dict[str, Any],
                            candidate_ids: list[str]) -> tuple[str, list[str], str, list[str]]:
    required = {"memory_text", "source_evidence", "recommended_action",
                "discouraged_actions"}
    if set(payload) != required:
        raise ValueError(f"memory JSON keys must be exactly {sorted(required)}")
    memory_text = payload["memory_text"]
    source_evidence = payload["source_evidence"]
    recommended_action = payload["recommended_action"]
    discouraged_actions = payload["discouraged_actions"]
    if not isinstance(memory_text, str) or not memory_text.strip():
        raise ValueError("memory_text must be a non-empty string")
    if (not isinstance(source_evidence, list) or not source_evidence
            or any(not isinstance(item, str) for item in source_evidence)):
        raise ValueError("source_evidence must be a non-empty string list")
    if recommended_action not in candidate_ids:
        raise ValueError("recommended_action is not a candidate ID")
    if (not isinstance(discouraged_actions, list)
            or any(action not in candidate_ids for action in discouraged_actions)):
        raise ValueError("discouraged_actions contains an unknown ID")
    return memory_text.strip(), source_evidence, recommended_action, discouraged_actions


def generate_memory(backend: LocalCausalLM, instance: dict[str, Any],
                    trajectory: list[dict[str, Any]], *,
                    max_new_tokens: int) -> MemoryGenerationResult:
    raw = backend.generate(build_memory_messages(instance, trajectory),
                           max_new_tokens=max_new_tokens)
    candidate_ids = [tool["id"] for tool in instance["tools"]]
    try:
        payload = extract_first_json_object(raw)
        memory_text, evidence, recommended, discouraged = validate_memory_payload(
            payload, candidate_ids)
    except (ValueError, TypeError) as error:
        return MemoryGenerationResult(raw, False, str(error), None, [], None, [], False)
    return MemoryGenerationResult(
        raw, True, None, memory_text, evidence, recommended, discouraged,
        detect_absolute_rule(memory_text))
