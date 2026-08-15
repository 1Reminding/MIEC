"""Native ToolMaze execution adapter for E03-A stream validation."""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def canonical_evidence(
    *,
    tool_name: str,
    arguments: dict[str, Any],
    status: str,
    output: dict[str, Any],
) -> dict[str, Any]:
    """Serialize only policy-visible action/outcome semantics."""
    return {
        "tool_name": tool_name,
        "arguments": copy.deepcopy(arguments),
        "status": status,
        "output": copy.deepcopy(output),
    }


@dataclass
class ToolMazeSnapshot:
    context: Any
    fault_map: dict[str, dict[str, Any]]


class ToolMazeStreamEnvironment:
    """Execute real local ToolMaze plugins with one optional frozen fault."""

    def __init__(
        self,
        toolmaze_root: Path,
        *,
        fault_map: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.toolmaze_root = toolmaze_root.resolve()
        if str(self.toolmaze_root) not in sys.path:
            sys.path.insert(0, str(self.toolmaze_root))

        from toolmaze.core import ExecutionContext, ToolExecutor
        from tools.loader import ToolLoader

        definitions = self.toolmaze_root / "tools" / "definitions"
        plugins = self.toolmaze_root / "tools" / "plugins"
        self.loader = ToolLoader(str(definitions))
        self.executor = ToolExecutor(
            plugins_dir=str(plugins),
            definitions_dir=str(definitions),
            loader=self.loader,
        )
        self.context = ExecutionContext(user_input={})
        self.fault_map = copy.deepcopy(fault_map or {})

    def snapshot(self) -> ToolMazeSnapshot:
        return ToolMazeSnapshot(
            context=self.context.clone(),
            fault_map=copy.deepcopy(self.fault_map),
        )

    def restore(self, snapshot: ToolMazeSnapshot) -> None:
        self.context = snapshot.context.clone()
        self.fault_map = copy.deepcopy(snapshot.fault_map)

    def state_payload(self) -> dict[str, Any]:
        return {
            "history": self.context.to_trace(),
            "data": copy.deepcopy(self.context.data),
            "user_input": copy.deepcopy(self.context.user_input),
            "metadata": copy.deepcopy(self.context.metadata),
            "fault_map": copy.deepcopy(self.fault_map),
        }

    def state_hash(self) -> str:
        return sha256_json(self.state_payload())

    def tool_definition(self, tool_name: str) -> dict[str, Any]:
        definition = self.loader.get_tool_by_name(tool_name)
        if definition is None:
            raise KeyError(f"unknown ToolMaze tool: {tool_name}")
        return copy.deepcopy(definition)

    def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        step = len(self.context.history) + 1
        call_arguments = copy.deepcopy(arguments)
        if tool_name in self.fault_map:
            fault = self.fault_map[tool_name]
            output = copy.deepcopy(fault["output"])
            status = str(fault["status"])
            self.context.record(
                step,
                tool_name,
                call_arguments,
                output,
                status,
                is_perturbed=True,
            )
        else:
            output = self.executor.execute(
                tool_name,
                call_arguments,
                self.context,
                step,
            )
            record = self.context.history[-1]
            status = (
                record.status.value
                if hasattr(record.status, "value")
                else str(record.status)
            )
        return canonical_evidence(
            tool_name=tool_name,
            arguments=call_arguments,
            status=status,
            output=output,
        )

    def run_path(
        self,
        execution_trace: list[dict[str, Any]],
        *,
        stop_on_error: bool = True,
    ) -> dict[str, Any]:
        evidence: list[dict[str, Any]] = []
        for step in execution_trace:
            item = self.execute(step["tool_name"], step["arguments"])
            evidence.append(item)
            if stop_on_error and item["status"] == "error":
                break
        success = bool(
            len(evidence) == len(execution_trace)
            and all(item["status"] == "success" for item in evidence)
        )
        return {
            "success": success,
            "executed_steps": len(evidence),
            "evidence": evidence,
            "final_state_sha256": self.state_hash(),
        }


def fault_from_step(step: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if not step.get("is_perturbed"):
        raise ValueError("fault step is not marked is_perturbed")
    return {
        step["tool_name"]: {
            "output": copy.deepcopy(step.get("output", {})),
            "status": str(step.get("status", "error")),
        }
    }
