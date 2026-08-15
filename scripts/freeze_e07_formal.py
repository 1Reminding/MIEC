#!/usr/bin/env python
"""Freeze E07 inputs, implementation, baselines, configs, and checkpoints after debug."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from agentmemory.evaluation.provenance import sha256_file
from agentmemory.scripts.run_e02a import hash_checkpoint, write_json
from agentmemory.scripts.run_e07_model import IMPLEMENTATION_FILES, resolve


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol", type=Path, default=PROJECT_ROOT / "configs/e07/protocol.json"
    )
    args = parser.parse_args()
    protocol_path = args.protocol.resolve()
    protocol = json.loads(protocol_path.read_text())
    output_path = resolve(protocol["outputs"]["formal_freeze_manifest"])
    if output_path.exists():
        raise FileExistsError("E07 formal freeze already exists")

    debug_config = PROJECT_ROOT / "configs/e07/qwen_debug.json"
    debug_raw = PROJECT_ROOT / "results/e07/debug/e07_qwen_debug_records.jsonl"
    debug_report = PROJECT_ROOT / "results/e07/debug/e07_qwen_debug_report.json"
    debug = json.loads(debug_report.read_text())
    if debug["status"] != "PASS" or debug["record_count"] != 78:
        raise RuntimeError("formal freeze requires the preregistered 78-record debug PASS")

    frozen_paths = [
        protocol_path,
        PROJECT_ROOT / "MIEC_MASTER_v1.6_0814.md",
        resolve(protocol["inputs"]["prior_exclusions"]),
        PROJECT_ROOT / "data/e07/e07_candidates.jsonl",
        resolve(protocol["inputs"]["scenarios"]),
        resolve(protocol["inputs"]["selection_manifest"]),
        resolve(protocol["outputs"]["memories"]),
        resolve(protocol["outputs"]["memory_manifest"]),
        PROJECT_ROOT / "data/e07/e07_qwen_memories.jsonl",
        PROJECT_ROOT / "data/e07/e07_llama_memories.jsonl",
        PROJECT_ROOT / "results/e07/aggregate/e07_qwen_memory_report.json",
        PROJECT_ROOT / "results/e07/aggregate/e07_llama_memory_report.json",
        debug_config,
        debug_raw,
        debug_report,
        PROJECT_ROOT / "scripts/prepare_e07_exclusions.py",
        PROJECT_ROOT / "scripts/prepare_e07_holdout.py",
        PROJECT_ROOT / "scripts/generate_e07_memories.py",
        PROJECT_ROOT / "scripts/finalize_e07_memories.py",
        PROJECT_ROOT / "scripts/freeze_e07_formal.py",
        PROJECT_ROOT / "tests/test_e07_long_horizon.py",
        *[PROJECT_ROOT / path for path in IMPLEMENTATION_FILES],
    ]
    baseline_paths = []
    for stage in ("e04a", "e05a", "e06a"):
        for path in sorted((PROJECT_ROOT / f"results/{stage}").rglob("*")):
            if path.is_file():
                baseline_paths.append(path)
    frozen_paths.extend(baseline_paths)
    missing = [str(path) for path in frozen_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing freeze inputs: {missing}")
    if len({path.resolve() for path in frozen_paths}) != len(frozen_paths):
        raise RuntimeError("duplicate E07 freeze path")

    checkpoint_sha256 = {}
    checkpoint_files = {}
    formal_config_sha256 = {}
    for model_key, model_path in protocol["models"].items():
        digest, files = hash_checkpoint(Path(model_path).resolve())
        checkpoint_sha256[model_key] = digest
        checkpoint_files[model_key] = files
        formal_config_sha256[model_key] = sha256_file(
            PROJECT_ROOT / f"configs/e07/{model_key}_formal.json"
        )
    manifest = {
        "schema_version": 1,
        "experiment": "E07-formal-freeze",
        "status": "FROZEN_AFTER_DEBUG_PASS",
        "debug": {
            "config_sha256": sha256_file(debug_config),
            "raw_sha256": sha256_file(debug_raw),
            "report_sha256": sha256_file(debug_report),
            "record_count": debug["record_count"],
            "integrity": debug["integrity"],
        },
        "frozen_design": {
            "holdout_rule": "LLM-untouched structural holdout; no behavioral filtering",
            "invalid_memory_policy": "single-shot invalid memories remain frozen and are excluded",
            "runtime": protocol["runtime"],
            "gates": protocol["gates"],
            "statistics": protocol["statistics"],
            "decision_rule": protocol["decision_operationalization"],
        },
        "frozen_file_sha256": {
            str(path.resolve()): sha256_file(path) for path in frozen_paths
        },
        "baseline_stage_file_count": len(baseline_paths),
        "formal_config_sha256": formal_config_sha256,
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_files": checkpoint_files,
    }
    write_json(manifest, output_path)
    print(json.dumps({
        "status": manifest["status"],
        "frozen_files": len(frozen_paths),
        "baseline_files": len(baseline_paths),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
