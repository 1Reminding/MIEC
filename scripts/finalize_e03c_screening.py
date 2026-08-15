#!/usr/bin/env python
"""Finalize E03-C recoverability screening and enforce the R1 stop."""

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
from agentmemory.evaluation.e03c_toolmaze import (
    common_recoverable_selection,
)
from agentmemory.evaluation.provenance import (
    build_source_provenance,
    sha256_file,
    write_run_manifest,
)
from agentmemory.scripts.run_e02a import (
    combined_input_hash,
    write_json,
    write_jsonl,
)


IMPLEMENTATION_FILES = (
    "evaluation/e03b_toolmaze.py",
    "evaluation/e03c_toolmaze.py",
    "evaluation/provenance.py",
    "scripts/finalize_e03c_screening.py",
)


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/e03c/protocol.json",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    protocol = json.loads(config_path.read_text(encoding="utf-8"))
    pool_path = resolve(protocol["outputs"]["untouched_pool"])
    raw_paths = {
        model: resolve(protocol["outputs"][f"screening_{model}"])
        for model in ("qwen", "llama")
    }
    model_report_paths = {
        model: (
            PROJECT_ROOT
            / f"results/e03c/screening/"
            / f"e03c_{model}_screening_report.json"
        )
        for model in ("qwen", "llama")
    }
    model_manifest_paths = {
        model: (
            PROJECT_ROOT
            / f"results/e03c/screening/"
            / f"e03c_{model}_screening_manifest.json"
        )
        for model in ("qwen", "llama")
    }
    report_path = resolve(protocol["outputs"]["screening_report"])
    selected_path = resolve(protocol["outputs"]["selected_streams"])
    manifest_path = resolve(protocol["outputs"]["selection_manifest"])
    existing = [
        path for path in (report_path, selected_path, manifest_path)
        if path.exists()
    ]
    if existing and not args.overwrite:
        raise FileExistsError(
            "screening final outputs exist; pass --overwrite: "
            + ", ".join(str(path) for path in existing)
        )

    streams = read_jsonl(pool_path)
    summaries = []
    model_reports = {}
    for model in ("qwen", "llama"):
        model_manifest = json.loads(
            model_manifest_paths[model].read_text(encoding="utf-8")
        )
        if model_manifest["status"] != "PASS":
            raise RuntimeError(f"{model} screening manifest failed")
        if (
            model_manifest["outputs"]["raw"]["sha256"]
            != sha256_file(raw_paths[model])
        ):
            raise RuntimeError(f"{model} screening raw hash mismatch")
        model_report = json.loads(
            model_report_paths[model].read_text(encoding="utf-8")
        )
        if model_report["status"] != "PASS":
            raise RuntimeError(f"{model} screening report failed")
        model_reports[model] = model_report
        summaries.extend(model_report["summaries"])

    selected, common = common_recoverable_selection(
        streams,
        summaries,
        ["qwen", "llama"],
    )
    minimum = int(protocol["gates"]["r1_min_common_recoverable_tasks"])
    r1_pass = (
        common["common_recoverable_distinct_tasks"] >= minimum
    )
    if r1_pass:
        operational_decision = "GO TO MODEL-NATIVE MEMORY GENERATION"
        final_decision = None
    else:
        operational_decision = (
            "REDIRECT — ToolMaze restored-path competence is insufficient"
        )
        final_decision = (
            "NO-GO — TOOLMAZE IS NOT A CLEAN DOMAIN FOR THE FULL MIEC STORY"
        )
    report = {
        "schema_version": 1,
        "experiment": "E03-C",
        "status": "SCREENING_COMPLETE",
        "untouched_pool": {
            "stream_count": len(streams),
            "distinct_base_tasks": len(
                {row["base_task_id"] for row in streams}
            ),
            "overlap_with_e03b": 0,
        },
        "by_model": {
            model: {
                "recoverable_stream_count": model_reports[model][
                    "recoverable_stream_count"
                ],
                "recoverable_distinct_tasks": model_reports[model][
                    "recoverable_distinct_tasks"
                ],
                "screened_stream_count": model_reports[model][
                    "stream_count"
                ],
                "screening_record_count": model_reports[model][
                    "record_count"
                ],
            }
            for model in ("qwen", "llama")
        },
        "common": common,
        "selected_stream_ids": [
            row["stream_id"] for row in selected
        ],
        "gates": {
            "R1": {
                "status": "PASS" if r1_pass else "FAIL",
                "common_recoverable_distinct_tasks": common[
                    "common_recoverable_distinct_tasks"
                ],
                "minimum": minimum,
            },
            "R2": {"status": "NOT_RUN", "reason": "R1 stop"},
            "R3": {"status": "NOT_RUN", "reason": "R1 stop"},
            "R4": {"status": "NOT_RUN", "reason": "R1 stop"},
            "R5": {"status": "NOT_RUN", "reason": "R1 stop"},
            "R6": {"status": "NOT_RUN", "reason": "R1 stop"},
        },
        "operational_stop": operational_decision,
        "final_decision": final_decision,
        "execution_boundaries": {
            "model_native_memories_generated": False,
            "source_validation_run": False,
            "formal_target_c_d_nm_run": False,
            "csa": False,
            "mistral": False,
            "api": False,
            "expanded_full_pool_target_run": False,
        },
    }
    write_jsonl(selected, selected_path, overwrite=args.overwrite)
    write_json(report, report_path)
    inputs = [
        config_path,
        pool_path,
        *raw_paths.values(),
        *model_report_paths.values(),
        *model_manifest_paths.values(),
    ]
    provenance = build_source_provenance(
        PROJECT_ROOT,
        config_path,
        implementation_files=IMPLEMENTATION_FILES,
    )
    provenance["data_sha256"] = combined_input_hash(inputs)
    provenance["input_file_sha256"] = {
        str(path): sha256_file(path) for path in inputs
    }
    write_run_manifest(
        provenance=provenance,
        destination=manifest_path,
        output_files={
            "qwen_screening_raw": raw_paths["qwen"],
            "llama_screening_raw": raw_paths["llama"],
            "selected_common_recoverable": selected_path,
            "screening_report": report_path,
        },
        raw_record_count=(
            sum(
                model_reports[model]["record_count"]
                for model in ("qwen", "llama")
            )
        ),
        status="R1_FAIL_STOP" if not r1_pass else "R1_PASS",
        command=[sys.executable, *sys.argv],
        experiment="E03-C",
        extra_metadata={
            "gates": report["gates"],
            "operational_stop": operational_decision,
            "final_decision": final_decision,
            "formal_target_run": False,
        },
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
