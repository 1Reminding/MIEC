#!/usr/bin/env python
"""Freeze E04-A formal configs and implementation after the required debug run."""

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
from agentmemory.scripts.run_e02a import write_json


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
    debug_report_path = PROJECT_ROOT / "results/e04a/debug/e04a_qwen_debug_report.json"
    debug = json.loads(debug_report_path.read_text())
    if debug["status"] != "PASS" or debug["scenario_count"] != 2 or debug["seed_count"] != 1:
        raise RuntimeError("required 2-scenario Qwen one-seed debug did not pass")
    destination = resolve(protocol["outputs"]["formal_freeze_manifest"])
    if destination.exists() and not args.overwrite:
        raise FileExistsError("formal freeze manifest exists")
    formal_configs = {
        model: PROJECT_ROOT / f"configs/e04a/{model}_formal.json"
        for model in ("qwen", "llama")
    }
    frozen_files = [
        protocol_path,
        resolve(protocol["outputs"]["scenarios"]),
        resolve(protocol["outputs"]["memories"]),
        resolve(protocol["outputs"]["selection_manifest"]),
        resolve(protocol["outputs"]["memory_manifest"]),
        PROJECT_ROOT / "configs/e04a/analyze.json",
        PROJECT_ROOT / "evaluation/e04a_toolsandbox.py",
        PROJECT_ROOT / "evaluation/e04a_metrics.py",
        PROJECT_ROOT / "scripts/run_e04a_model.py",
        PROJECT_ROOT / "scripts/analyze_e04a.py",
    ]
    manifest = {
        "schema_version": 1,
        "experiment": "E04-A-formal-freeze",
        "status": "FROZEN",
        "debug": {
            "report": str(debug_report_path),
            "report_sha256": sha256_file(debug_report_path),
            "record_count": debug["record_count"],
            "integrity": debug["integrity"],
        },
        "formal_config_sha256": {
            model: sha256_file(path) for model, path in formal_configs.items()
        },
        "checkpoint_sha256": {
            model: json.loads(
                (PROJECT_ROOT / f"results/e04a/aggregate/e04a_{model}_memory_report.json").read_text()
            )["input_hashes"]["checkpoint"]
            for model in formal_configs
        },
        "frozen_file_sha256": {
            str(path.resolve()): sha256_file(path) for path in frozen_files
        },
        "selection_replacement_allowed": False,
        "threshold_modification_allowed": False,
        "formal_outputs_preexisting": any(
            (PROJECT_ROOT / f"results/e04a/raw/e04a_{model}_records.jsonl").exists()
            for model in formal_configs
        ),
    }
    if manifest["formal_outputs_preexisting"]:
        raise RuntimeError("formal output exists before freeze")
    write_json(manifest, destination)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
