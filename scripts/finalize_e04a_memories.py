#!/usr/bin/env python
"""Combine frozen per-model E04-A memory files and write provenance."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from agentmemory.evaluation.e03b_toolmaze import read_jsonl
from agentmemory.evaluation.provenance import sha256_file
from agentmemory.scripts.run_e02a import write_json, write_jsonl


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    protocol_path = args.protocol.resolve()
    protocol = json.loads(protocol_path.read_text())
    output_path = resolve(protocol["outputs"]["memories"])
    manifest_path = resolve(protocol["outputs"]["memory_manifest"])
    if any(path.exists() for path in (output_path, manifest_path)) and not args.overwrite:
        raise FileExistsError("combined memory outputs exist; pass --overwrite")
    paths = {
        model: PROJECT_ROOT / f"data/e04a/e04a_{model}_memories.jsonl"
        for model in ("qwen", "llama")
    }
    reports = {
        model: PROJECT_ROOT / f"results/e04a/aggregate/e04a_{model}_memory_report.json"
        for model in paths
    }
    rows = [row for model in ("qwen", "llama") for row in read_jsonl(paths[model])]
    expected = int(protocol["selection"]["count"])
    if len(rows) != 2 * expected:
        raise RuntimeError("combined memory file must contain 30 model-scenario rows")
    keys = {(row["model"], row["candidate_id"]) for row in rows}
    if len(keys) != len(rows) or any(not row["memory_valid"] for row in rows):
        raise RuntimeError("combined memories are duplicate or invalid")
    write_jsonl(rows, output_path, overwrite=args.overwrite)
    manifest = {
        "schema_version": 1,
        "experiment": "E04-A-memory",
        "status": (
            "PASS_WITH_RECORDED_DETERMINISTIC_RECOVERY"
            if any(
                row["origin"].get("deterministic_recovery_after_unsaved_validation_abort")
                for row in rows
            )
            else "PASS"
        ),
        "model_scenario_count": len(rows),
        "scenario_count": len({row["candidate_id"] for row in rows}),
        "reused_count": sum(row["reused_exact_e03d_model_scenario"] for row in rows),
        "new_generation_count": sum(row["generated_in_e04a"] for row in rows),
        "all_valid": all(row["memory_valid"] for row in rows),
        "rewrite_count": sum(row["rewrite_or_repair"] for row in rows),
        "deterministic_recovery_count": sum(
            bool(row["origin"].get("deterministic_recovery_after_unsaved_validation_abort"))
            for row in rows
        ),
        "input_hashes": {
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
