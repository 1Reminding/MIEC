#!/usr/bin/env python
"""Aggregate E03-D ToolSandbox recoverability and enforce TS-R."""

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
from agentmemory.evaluation.e03d_toolsandbox import common_recoverable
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
    candidates_path = resolve(protocol["outputs"]["toolsandbox_candidates"])
    candidates = read_jsonl(candidates_path)
    reports = {}
    report_paths = {}
    for model_key in ("qwen", "llama"):
        config_path = PROJECT_ROOT / "configs" / "e03d" / f"{model_key}.json"
        config = json.loads(config_path.read_text())
        path = resolve(config["outputs"]["recoverability_report"])
        reports[model_key] = json.loads(path.read_text())
        report_paths[model_key] = path
    common = common_recoverable(reports, candidates)
    distinct = len({row["base_scenario"] for row in common})
    gate = (
        len(common)
        >= int(protocol["screening"]["min_common_recoverable_candidates"])
        and distinct
        >= int(protocol["screening"]["min_common_recoverable_base_scenarios"])
    )
    selected = common[: int(protocol["memory"]["max_candidates"])] if gate else []
    common_path = resolve(protocol["outputs"]["toolsandbox_common_recoverable"])
    selection_path = resolve(protocol["outputs"]["toolsandbox_memory_selection"])
    aggregate_path = resolve(protocol["outputs"]["toolsandbox_screening_report"])
    if any(path.exists() for path in (common_path, selection_path, aggregate_path)) and not args.overwrite:
        raise FileExistsError("aggregate outputs exist; pass --overwrite")
    report = {
        "schema_version": 1,
        "experiment": "E03-D-ToolSandbox-TS-R",
        "status": "PASS" if gate else "FAIL",
        "by_model": {
            key: {
                "recoverable_candidate_count": value[
                    "recoverable_candidate_count"
                ],
                "recoverable_distinct_base_scenarios": value[
                    "recoverable_distinct_base_scenarios"
                ],
            }
            for key, value in reports.items()
        },
        "common_recoverable_candidate_count": len(common),
        "common_recoverable_distinct_base_scenarios": distinct,
        "memory_selection_count": len(selected),
        "gate": {
            "name": "TS-R",
            "min_common_candidates": protocol["screening"][
                "min_common_recoverable_candidates"
            ],
            "min_common_base_scenarios": protocol["screening"][
                "min_common_recoverable_base_scenarios"
            ],
            "status": "PASS" if gate else "FAIL",
        },
        "input_hashes": {
            "protocol": sha256_file(protocol_path),
            "candidates": sha256_file(candidates_path),
            **{
                f"{key}_report": sha256_file(path)
                for key, path in report_paths.items()
            },
        },
    }
    write_jsonl(common, common_path, overwrite=args.overwrite)
    write_jsonl(selected, selection_path, overwrite=args.overwrite)
    write_json(report, aggregate_path)
    print(json.dumps(report, indent=2))
    return 0 if gate else 2


if __name__ == "__main__":
    raise SystemExit(main())
