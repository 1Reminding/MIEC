#!/usr/bin/env python
"""Aggregate E03-D ToolSandbox TS-M and emit selection only on full pass."""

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
    environment_path = resolve(
        protocol["outputs"]["toolsandbox_environment_report"]
    )
    screening_path = resolve(protocol["outputs"]["toolsandbox_screening_report"])
    environment = json.loads(environment_path.read_text())
    screening = json.loads(screening_path.read_text())
    reports = {}
    report_paths = {}
    for model_key in ("qwen", "llama"):
        config = json.loads(
            (PROJECT_ROOT / "configs" / "e03d" / f"{model_key}.json").read_text()
        )
        path = resolve(config["outputs"]["memory_report"])
        reports[model_key] = json.loads(path.read_text())
        report_paths[model_key] = path
    threshold = float(protocol["memory"]["min_source_positive_rate_each_model"])
    gate = all(report["source_positive_rate"] >= threshold for report in reports.values())
    memory_aggregate_path = resolve(
        protocol["outputs"]["toolsandbox_memory_report"]
    )
    final_path = resolve(protocol["outputs"]["final_report"])
    if memory_aggregate_path.exists() and not args.overwrite:
        raise FileExistsError("memory aggregate exists; pass --overwrite")
    aggregate = {
        "schema_version": 1,
        "experiment": "E03-D-ToolSandbox-TS-M",
        "status": "PASS" if gate else "FAIL",
        "by_model": {
            key: {
                "candidate_count": report["candidate_count"],
                "source_positive_count": report["source_positive_count"],
                "source_positive_rate": report["source_positive_rate"],
            }
            for key, report in reports.items()
        },
        "gate": {
            "name": "TS-M",
            "min_source_positive_rate_each_model": threshold,
            "status": "PASS" if gate else "FAIL",
        },
        "input_hashes": {
            "protocol": sha256_file(protocol_path),
            "environment": sha256_file(environment_path),
            "screening": sha256_file(screening_path),
            **{
                f"{key}_memory_report": sha256_file(path)
                for key, path in report_paths.items()
            },
        },
    }
    write_json(aggregate, memory_aggregate_path)
    if gate:
        if final_path.exists() and not args.overwrite:
            raise FileExistsError("final report exists; pass --overwrite")
        final = {
            "schema_version": 1,
            "experiment": "E03-D",
            "status": "COMPLETE",
            "toolsandbox": {
                "install_status": environment["install"],
                "candidate_yield": environment["scan"],
                "TS_R": screening["gate"],
                "common_recoverable_candidate_count": screening[
                    "common_recoverable_candidate_count"
                ],
                "common_recoverable_distinct_base_scenarios": screening[
                    "common_recoverable_distinct_base_scenarios"
                ],
                "TS_M": aggregate["gate"],
                "source_positive": aggregate["by_model"],
                "status": "SELECTED",
            },
            "appworld": {"status": "NOT_RUN", "reason": "ToolSandbox selected"},
            "selected_domain": "ToolSandbox",
            "rejection_analysis": {
                "static_rejection_count": environment["scan"]["rejection_count"],
                "external_api_scenarios_excluded": True,
                "formal_c_d_nm_run": False,
            },
            "final_decision": "GO — TOOLSANDBOX SELECTED",
            "next_step": (
                "Design a separately frozen realistic-domain MIEC protocol; do not infer "
                "formal C/D/NM effects from this feasibility scan."
            ),
        }
        write_json(final, final_path)
    print(json.dumps(aggregate, indent=2))
    return 0 if gate else 2


if __name__ == "__main__":
    raise SystemExit(main())
