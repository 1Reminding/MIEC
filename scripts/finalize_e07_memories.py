#!/usr/bin/env python
"""Combine frozen per-model E07 memories without rewriting invalid artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from agentmemory.evaluation.e07_toolsandbox import read_jsonl
from agentmemory.evaluation.provenance import sha256_file
from agentmemory.scripts.run_e02a import write_json, write_jsonl


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args()
    protocol_path = args.protocol.resolve()
    protocol = json.loads(protocol_path.read_text())
    output_path = resolve(protocol["outputs"]["memories"])
    manifest_path = resolve(protocol["outputs"]["memory_manifest"])
    if output_path.exists() or manifest_path.exists():
        raise FileExistsError("combined E07 memory outputs already exist")
    paths = {
        model: PROJECT_ROOT / f"data/e07/e07_{model}_memories.jsonl"
        for model in ("qwen", "llama")
    }
    reports = {
        model: PROJECT_ROOT / f"results/e07/aggregate/e07_{model}_memory_report.json"
        for model in paths
    }
    rows = [row for model in ("qwen", "llama") for row in read_jsonl(paths[model])]
    if len(rows) != 40:
        raise RuntimeError("E07 combined memory file must contain 40 model-scenario rows")
    keys = {(row["model"], row["candidate_id"]) for row in rows}
    if len(keys) != len(rows):
        raise RuntimeError("duplicate E07 model-scenario memory")
    write_jsonl(rows, output_path, overwrite=False)
    valid_count = sum(row["memory_valid"] for row in rows)
    manifest = {
        "schema_version": 1,
        "experiment": "E07-memory",
        "status": (
            "PASS" if valid_count == len(rows) else "PASS_WITH_FROZEN_INVALID_MEMORIES"
        ),
        "model_scenario_count": len(rows),
        "scenario_count": len({row["candidate_id"] for row in rows}),
        "valid_count": valid_count,
        "invalid_count": len(rows) - valid_count,
        "all_generated_once": all(row["generation_attempt_count"] == 1 for row in rows),
        "regeneration_count": 0,
        "rewrite_count": 0,
        "valid_by_model": {
            model: sum(row["memory_valid"] for row in rows if row["model"] == model)
            for model in ("qwen", "llama")
        },
        "input_sha256": {
            **{f"{model}_memories": sha256_file(path) for model, path in paths.items()},
            **{f"{model}_report": sha256_file(path) for model, path in reports.items()},
            "protocol": sha256_file(protocol_path),
        },
        "output_sha256": sha256_file(output_path),
    }
    write_json(manifest, manifest_path)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
