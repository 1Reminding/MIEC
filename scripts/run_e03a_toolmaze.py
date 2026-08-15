#!/usr/bin/env python
"""Run E03-A ToolMaze stream feasibility and generator validation."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from agentmemory.envs.toolmaze_stream import sha256_json
from agentmemory.evaluation.e03a_toolmaze import (
    REQUIRED_STREAM_FIELDS,
    build_report,
    generate_streams,
    inspect_toolmaze_inputs,
    load_e03a_config,
)
from agentmemory.evaluation.provenance import (
    build_source_provenance,
    write_run_manifest,
)
from agentmemory.scripts.run_e02a import write_csv, write_json, write_jsonl


IMPLEMENTATION_FILES = (
    "agents/candidate_scorer.py",
    "envs/toolmaze_stream.py",
    "evaluation/e03a_toolmaze.py",
    "evaluation/provenance.py",
    "scripts/run_e03a_toolmaze.py",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/e03a/toolmaze_stream.json",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def git_value(root: Path, *arguments: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(root), *arguments],
        text=True,
    ).strip()


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_e03a_config(config_path)
    toolmaze_root = Path(config["toolmaze_root"]).resolve()
    if not toolmaze_root.is_dir():
        raise FileNotFoundError(toolmaze_root)

    commit = git_value(toolmaze_root, "rev-parse", "HEAD")
    git_status = git_value(toolmaze_root, "status", "--short")
    if git_status:
        raise RuntimeError(
            "ToolMaze worktree must be clean before E03-A input hashing"
        )

    data_root = PROJECT_ROOT / config["outputs"]["data_root"]
    results_root = PROJECT_ROOT / config["outputs"]["results_root"]
    candidates_path = data_root / config["outputs"]["candidates"]
    core_path = data_root / config["outputs"]["core"]
    reserve_path = data_root / config["outputs"]["reserve"]
    rejections_path = data_root / config["outputs"]["rejections"]
    summary_path = results_root / config["outputs"]["summary"]
    report_path = results_root / config["outputs"]["report"]
    manifest_path = results_root / config["outputs"]["manifest"]
    destinations = (
        candidates_path,
        core_path,
        reserve_path,
        rejections_path,
        summary_path,
        report_path,
        manifest_path,
    )
    existing = [path for path in destinations if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "E03-A outputs exist; pass --overwrite: "
            + ", ".join(str(path) for path in existing)
        )

    resource_hashes = inspect_toolmaze_inputs(
        toolmaze_root,
        config["complexities"],
    )
    provenance = build_source_provenance(
        PROJECT_ROOT,
        config_path,
        implementation_files=IMPLEMENTATION_FILES,
    )
    provenance.update(
        {
            "data_sha256": resource_hashes["combined"]["sha256"],
            "toolmaze_commit": commit,
            "toolmaze_git_clean": True,
            "toolmaze_input_group_hashes": resource_hashes,
        }
    )
    record_provenance = {
        "config_sha256": provenance["config_sha256"],
        "implementation_sha256": provenance["implementation_sha256"],
        "toolmaze_input_sha256": provenance["data_sha256"],
        "toolmaze_commit": commit,
    }

    print("[E03-A] deterministic generation pass 1/2", flush=True)
    records = generate_streams(
        config=config,
        provenance=record_provenance,
    )
    print("[E03-A] deterministic generation pass 2/2", flush=True)
    replay = generate_streams(
        config=config,
        provenance=record_provenance,
    )
    deterministic = sha256_json(records) == sha256_json(replay)
    if not deterministic:
        raise RuntimeError("E03-A generator is not deterministic")

    for record in records:
        missing = [
            field for field in REQUIRED_STREAM_FIELDS if field not in record
        ]
        if missing:
            raise RuntimeError(
                f"{record['stream_id']} missing schema fields: {missing}"
            )

    core = [
        record for record in records
        if record["classification"] == "core"
    ]
    reserve = [
        record for record in records
        if record["classification"] == "reserve"
    ]
    rejected = [
        record for record in records
        if record["classification"] == "rejected"
    ]
    report, summary_rows = build_report(
        config=config,
        records=records,
        resource_hashes=resource_hashes,
        toolmaze_commit=commit,
        deterministic=deterministic,
    )

    write_jsonl(records, candidates_path, overwrite=args.overwrite)
    write_jsonl(core, core_path, overwrite=args.overwrite)
    write_jsonl(reserve, reserve_path, overwrite=args.overwrite)
    write_jsonl(rejected, rejections_path, overwrite=args.overwrite)
    write_csv(summary_rows, summary_path)
    write_json(report, report_path)
    write_run_manifest(
        provenance=provenance,
        destination=manifest_path,
        output_files={
            "candidates": candidates_path,
            "core_streams": core_path,
            "reserve_streams": reserve_path,
            "rejections": rejections_path,
            "summary": summary_path,
            "report": report_path,
        },
        raw_record_count=len(records),
        status=report["recommendation"],
        command=[sys.executable, *sys.argv],
        experiment="E03-A",
        extra_metadata={
            "toolmaze_path": str(toolmaze_root),
            "toolmaze_commit": commit,
            "candidate_count": len(records),
            "core_stream_count": len(core),
            "reserve_count": len(reserve),
            "rejection_count": len(rejected),
            "deterministic_regeneration": deterministic,
            "formal_llm_run": False,
        },
    )
    print(
        json.dumps(
            {
                "recommendation": report["recommendation"],
                "counts": report["counts"],
                "k_distribution": report["k_distribution"],
                "fault_type_distribution": report[
                    "fault_type_distribution"
                ],
                "rejection_reasons": report["rejection_reasons"],
                "gates": report["gates"],
                "deterministic": deterministic,
                "outputs": {
                    "report": str(report_path),
                    "manifest": str(manifest_path),
                },
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
