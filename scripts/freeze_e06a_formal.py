#!/usr/bin/env python
"""Freeze E06-A inputs, implementation, gates, configs, and checkpoints after debug."""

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
from agentmemory.scripts.run_e06a_model import IMPLEMENTATION_FILES, resolve


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROJECT_ROOT / "configs/e06a/protocol.json")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    protocol_path = args.protocol.resolve()
    protocol = json.loads(protocol_path.read_text())
    debug_config = PROJECT_ROOT / "configs/e06a/qwen_debug.json"
    debug_report = PROJECT_ROOT / "results/e06a/debug/e06a_qwen_debug_report.json"
    debug = json.loads(debug_report.read_text())
    if debug["status"] != "PASS" or debug["record_count"] != 40:
        raise RuntimeError("formal freeze requires the preregistered 40-record debug PASS")
    output_path = resolve(protocol["outputs"]["formal_freeze_manifest"])
    if output_path.exists() and not args.overwrite:
        raise FileExistsError("E06-A formal freeze exists; pass --overwrite")

    frozen_paths = [
        protocol_path,
        PROJECT_ROOT / "MIEC_MASTER_v1.5_0814.md",
        resolve(protocol["inputs"]["scenarios"]),
        resolve(protocol["inputs"]["memories"]),
        resolve(protocol["inputs"]["source_positive_summary"]),
        *[resolve(protocol["inputs"][key]) for key in (
            "e04a_qwen_raw", "e04a_llama_raw", "e04a_report", "e04a_manifest", "e04a_freeze",
            "e05a_qwen_raw", "e05a_llama_raw", "e05a_report", "e05a_manifest", "e05a_freeze",
        )],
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
        formal_config_sha256[model_key] = sha256_file(PROJECT_ROOT / f"configs/e06a/{model_key}_formal.json")
    manifest = {
        "schema_version": 1,
        "experiment": "E06-A-formal-freeze",
        "status": "FROZEN_AFTER_DEBUG_PASS",
        "debug": {
            "config_sha256": sha256_file(debug_config),
            "report_sha256": sha256_file(debug_report),
            "record_count": debug["record_count"],
            "integrity": debug["integrity"]["status"],
        },
        "frozen_design": {
            "p_withhold": protocol["runtime"]["p_withhold"],
            "ttl": protocol["runtime"]["ttl"],
            "gates": protocol["gates"],
            "statistics": protocol["statistics"],
            "runtime": protocol["runtime"],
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
