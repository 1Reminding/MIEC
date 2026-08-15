#!/usr/bin/env python
"""Build and verify the E03-C untouched E03-A stream pool."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from agentmemory.evaluation.e03b_toolmaze import (
    read_jsonl,
    validate_native_matched_evidence,
)
from agentmemory.evaluation.e03c_toolmaze import build_untouched_pool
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
    "envs/toolmaze_stream.py",
    "evaluation/e03b_toolmaze.py",
    "evaluation/e03c_toolmaze.py",
    "evaluation/provenance.py",
    "scripts/prepare_e03c_pool.py",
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
    config = json.loads(config_path.read_text(encoding="utf-8"))
    core_path = resolve(config["inputs"]["e03a_core_streams"])
    used_path = resolve(config["inputs"]["e03b_selected_streams"])
    pool_path = resolve(config["outputs"]["untouched_pool"])
    report_path = (
        PROJECT_ROOT / "results/e03c/aggregate/e03c_pool_report.json"
    )
    manifest_path = (
        PROJECT_ROOT / "results/e03c/aggregate/e03c_pool_manifest.json"
    )
    existing = [
        path for path in (pool_path, report_path, manifest_path)
        if path.exists()
    ]
    if existing and not args.overwrite:
        raise FileExistsError(
            "E03-C pool outputs exist; pass --overwrite: "
            + ", ".join(str(path) for path in existing)
        )
    core = read_jsonl(core_path)
    used = read_jsonl(used_path)
    if len(core) != int(config["inputs"]["expected_core_streams"]):
        raise ValueError("E03-A core count changed")
    if len(used) != int(config["inputs"]["expected_e03b_selected"]):
        raise ValueError("E03-B formal selection count changed")
    pool = build_untouched_pool(core, used)
    if len(pool) != int(config["inputs"]["expected_untouched_streams"]):
        raise ValueError("untouched pool count differs from frozen count")
    distinct = {row["base_task_id"] for row in pool}
    if len(distinct) != int(config["inputs"]["expected_untouched_tasks"]):
        raise ValueError("untouched pool task coverage changed")
    native = validate_native_matched_evidence(
        pool,
        Path(config["inputs"]["toolmaze_root"]),
    )
    if native["status"] != "PASS":
        raise RuntimeError("untouched native evidence/reset failed")
    report = {
        "schema_version": 1,
        "experiment": "E03-C-pool",
        "status": "PASS",
        "core_count": len(core),
        "e03b_excluded_stream_count": len(used),
        "untouched_stream_count": len(pool),
        "distinct_base_tasks": len(distinct),
        "k_distribution": {
            str(k): sum(row["action_count"] == k for row in pool)
            for k in (3, 4)
        },
        "overlap_with_e03b": 0,
        "native_matched_evidence": native,
        "selection_uses_model_results": False,
    }
    write_jsonl(pool, pool_path, overwrite=args.overwrite)
    write_json(report, report_path)
    provenance = build_source_provenance(
        PROJECT_ROOT,
        config_path,
        implementation_files=IMPLEMENTATION_FILES,
    )
    provenance["data_sha256"] = combined_input_hash(
        [core_path, used_path]
    )
    provenance["input_file_sha256"] = {
        str(core_path): sha256_file(core_path),
        str(used_path): sha256_file(used_path),
    }
    write_run_manifest(
        provenance=provenance,
        destination=manifest_path,
        output_files={"pool": pool_path, "report": report_path},
        raw_record_count=len(pool),
        status="PASS",
        command=[sys.executable, *sys.argv],
        experiment="E03-C-pool",
        extra_metadata={
            "excluded_by_stream_id_only": True,
            "e03b_target_results_used": False,
            "suppression_used": False,
        },
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
