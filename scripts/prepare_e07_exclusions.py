#!/usr/bin/env python
"""Freeze every ToolSandbox base scenario that previously received an LLM call."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any


PRIOR_ARTIFACTS = {
    "e03d_recoverability_qwen": "results/e03d/toolsandbox/qwen_recoverability.jsonl",
    "e03d_recoverability_llama": "results/e03d/toolsandbox/llama_recoverability.jsonl",
    "e03d_source_memory_qwen": "results/e03d/toolsandbox/qwen_memory_records.jsonl",
    "e03d_source_memory_llama": "results/e03d/toolsandbox/llama_memory_records.jsonl",
    "e04a_memory_qwen": "data/e04a/e04a_qwen_memories.jsonl",
    "e04a_memory_llama": "data/e04a/e04a_llama_memories.jsonl",
    "e04a_formal_qwen": "results/e04a/raw/e04a_qwen_records.jsonl",
    "e04a_formal_llama": "results/e04a/raw/e04a_llama_records.jsonl",
    "e04a_debug_qwen": "results/e04a/debug/e04a_qwen_debug_records.jsonl",
    "e05a_formal_qwen": "results/e05a/raw/e05a_qwen_records.jsonl",
    "e05a_formal_llama": "results/e05a/raw/e05a_llama_records.jsonl",
    "e05a_debug_qwen": "results/e05a/debug/e05a_qwen_debug_records.jsonl",
    "e06a_formal_qwen": "results/e06a/raw/e06a_qwen_records.jsonl",
    "e06a_formal_llama": "results/e06a/raw/e06a_llama_records.jsonl",
    "e06a_debug_qwen": "results/e06a/debug/e06a_qwen_debug_records.jsonl",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--tool-sandbox-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def row_base(row: dict[str, Any], label: str) -> str:
    value = row.get("base_scenario") or row.get("base_scenario_id")
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label}: missing base scenario identifier")
    return value


def main() -> int:
    args = parse_args()
    project_root = args.project_root.resolve()
    tool_root = args.tool_sandbox_root.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite frozen exclusions: {output}")
    for forbidden in (
        project_root / "data/e07/e07_candidates.jsonl",
        project_root / "data/e07/e07_scenarios.jsonl",
        project_root / "data/e07/e07_memories.jsonl",
    ):
        if forbidden.exists():
            raise RuntimeError(
                "E07 candidate/model artifacts exist before exclusion freeze: "
                f"{forbidden}"
            )

    official_commit = subprocess.check_output(
        ["git", "-C", str(tool_root), "rev-parse", "HEAD"], text=True
    ).strip()
    source_reports: dict[str, Any] = {}
    bases_by_source: dict[str, set[str]] = {}
    aliases: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: {
            "official_repository_keys": set(),
            "task_ids": set(),
            "project_candidate_ids": set(),
            "project_scenario_ids": set(),
        }
    )
    candidate_to_base: dict[str, str] = {}

    for label, relative in PRIOR_ARTIFACTS.items():
        path = project_root / relative
        if not path.is_file():
            raise FileNotFoundError(f"missing prior LLM-use artifact: {path}")
        rows = load_jsonl(path)
        bases: set[str] = set()
        candidates: set[str] = set()
        scenarios: set[str] = set()
        for row in rows:
            base = row_base(row, label)
            bases.add(base)
            aliases[base]["official_repository_keys"].add(base)
            task_id = row.get("task_id")
            if isinstance(task_id, str) and task_id:
                aliases[base]["task_ids"].add(task_id)
            candidate_id = row.get("candidate_id")
            if isinstance(candidate_id, str) and candidate_id:
                previous = candidate_to_base.setdefault(candidate_id, base)
                if previous != base:
                    raise ValueError(
                        f"ambiguous candidate alias {candidate_id}: {previous} vs {base}"
                    )
                aliases[base]["project_candidate_ids"].add(candidate_id)
                candidates.add(candidate_id)
            scenario_id = row.get("scenario_id")
            if isinstance(scenario_id, str) and scenario_id:
                aliases[base]["project_scenario_ids"].add(scenario_id)
                scenarios.add(scenario_id)
        bases_by_source[label] = bases
        source_reports[label] = {
            "path": str(path),
            "sha256": sha256_file(path),
            "record_count": len(rows),
            "base_scenario_count": len(bases),
            "candidate_id_count": len(candidates),
            "scenario_id_count": len(scenarios),
        }

    e03_qwen = bases_by_source["e03d_recoverability_qwen"]
    e03_llama = bases_by_source["e03d_recoverability_llama"]
    if e03_qwen != e03_llama:
        raise ValueError("E03-D recoverability base sets differ by model")
    all_bases = set().union(*bases_by_source.values())
    if not all_bases.issubset(e03_qwen):
        unexpected = sorted(all_bases - e03_qwen)
        raise ValueError(f"later-stage base outside E03-D screening set: {unexpected}")

    alias_rows = []
    for base in sorted(all_bases):
        row = {"base_scenario_id": base}
        row.update({key: sorted(value) for key, value in aliases[base].items()})
        alias_rows.append(row)

    payload = {
        "schema_version": 1,
        "experiment": "E07-prior-LLM-use-exclusions",
        "status": "FROZEN_BEFORE_E07_CANDIDATE_GENERATION",
        "definition": (
            "Every official ToolSandbox base scenario with any prior Qwen/Llama "
            "interaction in E03-D recoverability/source-memory screening or E04-A "
            "through E06-A. Structural program inspection alone is not prior LLM use."
        ),
        "tool_sandbox": {
            "path": str(tool_root),
            "commit": official_commit,
        },
        "base_scenario_count": len(all_bases),
        "base_scenario_ids": sorted(all_bases),
        "candidate_alias_count": len(candidate_to_base),
        "identifier_aliases": alias_rows,
        "sources": source_reports,
        "integrity": {
            "e03d_model_base_sets_identical": True,
            "all_later_stage_bases_subset_of_e03d_screening": True,
            "candidate_alias_mapping_unambiguous": True,
            "candidate_artifacts_absent_at_freeze": True,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({
        "output": str(output),
        "sha256": sha256_file(output),
        "base_scenario_count": len(all_bases),
        "candidate_alias_count": len(candidate_to_base),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
