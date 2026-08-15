#!/usr/bin/env python
"""Freeze E05-A inputs, implementation, configs, gates, and checkpoints after debug."""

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
from agentmemory.scripts.run_e05a_model import IMPLEMENTATION_FILES, resolve


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROJECT_ROOT / "configs/e05a/protocol.json")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    protocol_path = args.protocol.resolve()
    protocol = json.loads(protocol_path.read_text())
    debug_config = PROJECT_ROOT / "configs/e05a/qwen_debug.json"
    debug_report = PROJECT_ROOT / "results/e05a/debug/e05a_qwen_debug_report.json"
    debug = json.loads(debug_report.read_text())
    if debug["status"] != "PASS" or debug["record_count"] != 50:
        raise RuntimeError("formal freeze requires the preregistered 50-record debug PASS")
    output_path = resolve(protocol["outputs"]["formal_freeze_manifest"])
    if output_path.exists() and not args.overwrite:
        raise FileExistsError("E05-A formal freeze exists; pass --overwrite")

    frozen_paths = [
        protocol_path,
        resolve(protocol["inputs"]["scenarios"]),
        resolve(protocol["inputs"]["memories"]),
        resolve(protocol["inputs"]["source_positive_summary"]),
        resolve(protocol["inputs"]["e04a_report"]),
        resolve(protocol["inputs"]["e04a_selection_manifest"]),
        resolve(protocol["outputs"]["contracts"]),
        resolve(protocol["outputs"]["contract_report"]),
        *[PROJECT_ROOT / path for path in IMPLEMENTATION_FILES],
    ]
    missing = [str(path) for path in frozen_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing freeze inputs: {missing}")
    checkpoint_sha256 = {}
    checkpoint_files = {}
    formal_config_sha256 = {}
    for model_key, model_path in protocol["models"].items():
        digest, files = hash_checkpoint(Path(model_path).resolve())
        checkpoint_sha256[model_key] = digest
        checkpoint_files[model_key] = files
        formal_config_sha256[model_key] = sha256_file(
            PROJECT_ROOT / f"configs/e05a/{model_key}_formal.json"
        )
    manifest = {
        "schema_version": 1,
        "experiment": "E05-A-formal-freeze",
        "status": "FROZEN_AFTER_DEBUG_PASS",
        "debug": {
            "config_sha256": sha256_file(debug_config),
            "report_sha256": sha256_file(debug_report),
            "record_count": debug["record_count"],
            "integrity": debug["integrity"]["status"],
        },
        "frozen_design": {
            "oracle_contract": True,
            "betas": protocol["runtime"]["betas"],
            "primary_beta": protocol["runtime"]["primary_beta"],
            "methods": protocol["runtime"]["target_methods"],
            "no_drift_beta": protocol["runtime"]["no_drift_beta"],
            "gates": protocol["gates"],
            "statistics": protocol["statistics"],
            "config": protocol["runtime"],
        },
        "frozen_file_sha256": {str(path.resolve()): sha256_file(path) for path in frozen_paths},
        "formal_config_sha256": formal_config_sha256,
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_files": checkpoint_files,
    }
    write_json(manifest, output_path)
    print(json.dumps({"status": manifest["status"], "frozen_files": len(frozen_paths)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
