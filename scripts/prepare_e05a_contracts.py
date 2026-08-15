#!/usr/bin/env python
"""Freeze E05-A oracle contracts from E04-A environment ground truth."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from agentmemory.evaluation.e04a_toolsandbox import read_jsonl
from agentmemory.evaluation.e05a_toolsandbox import make_oracle_contract, validate_contract
from agentmemory.evaluation.provenance import sha256_file
from agentmemory.scripts.run_e02a import write_json, write_jsonl


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROJECT_ROOT / "configs/e05a/protocol.json")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    protocol_path = args.protocol.resolve()
    protocol = json.loads(protocol_path.read_text())
    scenarios_path = resolve(protocol["inputs"]["scenarios"])
    memories_path = resolve(protocol["inputs"]["memories"])
    output_path = resolve(protocol["outputs"]["contracts"])
    report_path = resolve(protocol["outputs"]["contract_report"])
    if (output_path.exists() or report_path.exists()) and not args.overwrite:
        raise FileExistsError("E05-A contract outputs exist; pass --overwrite")

    scenarios = read_jsonl(scenarios_path)
    memories = read_jsonl(memories_path)
    expected_models = list(protocol["models"])
    if len(scenarios) != 15 or len(memories) != 30:
        raise RuntimeError("E05-A must reuse exactly 15 E04-A scenarios and 30 memories")
    memory_keys = {(row["model"], row["candidate_id"]) for row in memories}
    contracts = []
    checks = []
    for model_key in expected_models:
        for candidate in scenarios:
            key = (model_key, candidate["candidate_id"])
            if key not in memory_keys:
                raise RuntimeError(f"missing frozen model-native memory: {key}")
            contract = make_oracle_contract(candidate, model_key)
            cell_checks = validate_contract(contract, candidate, model_key)
            if not all(cell_checks.values()):
                raise RuntimeError(f"invalid oracle contract {key}: {cell_checks}")
            contracts.append(contract)
            checks.append({"model": model_key, "candidate_id": candidate["candidate_id"], **cell_checks})

    contracts.sort(key=lambda row: row["memory_id"])
    report = {
        "schema_version": 1,
        "experiment": "E05-A-oracle-contract",
        "status": "PASS",
        "source": "E04-A frozen ToolSandbox environment ground truth",
        "contract_count": len(contracts),
        "scenario_count": len(scenarios),
        "model_count": len(expected_models),
        "fields": list(contracts[0]),
        "normal_decision_prompt_access": False,
        "audit_selection_and_falsification_only": True,
        "frozen_real_action_replay": {
            "source": "e04a_scenarios.real_action_outcomes",
            "matched_clone_reset_preflight": all(
                all(candidate["e04a_integrity"].values()) for candidate in scenarios
            ),
            "canonical_serializer": "E04-A canonical evidence serializer",
        },
        "input_sha256": {
            "protocol": sha256_file(protocol_path),
            "scenarios": sha256_file(scenarios_path),
            "memories": sha256_file(memories_path),
        },
        "checks": checks,
    }
    write_jsonl(contracts, output_path, overwrite=args.overwrite)
    write_json(report, report_path)
    print(json.dumps({"status": "PASS", "contracts": len(contracts)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
