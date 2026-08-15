#!/usr/bin/env python
"""Build the frozen E02-B cross-model report and manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from agentmemory.evaluation.e02a_frozenlake import load_jsonl
from agentmemory.evaluation.e02b_metrics import (
    build_cross_model_report,
    qwen_anchor_report,
)
from agentmemory.evaluation.provenance import (
    build_source_provenance,
    sha256_file,
    write_run_manifest,
)
from agentmemory.scripts.run_e02a import (
    combined_input_hash,
    resolve,
    write_csv,
    write_json,
)
from agentmemory.scripts.run_e02b_model import IMPLEMENTATION_FILES


ANALYSIS_IMPLEMENTATION_FILES = IMPLEMENTATION_FILES + (
    "scripts/analyze_e02b.py",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/e02b/analyze.json",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_upstream_manifest(
    manifest: dict[str, Any],
    report_path: Path,
) -> None:
    report_output = manifest["outputs"]["report"]
    if Path(report_output["path"]).resolve() != report_path.resolve():
        raise RuntimeError("upstream manifest report path mismatch")
    if sha256_file(report_path) != report_output["sha256"]:
        raise RuntimeError("upstream model report hash mismatch")


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_json(config_path)
    if config.get("experiment") != "E02-B-analysis":
        raise ValueError("invalid E02-B analysis config")
    output_root = resolve(PROJECT_ROOT, config["outputs"]["root"])
    summary_path = resolve(
        output_root, config["outputs"]["cross_model_summary"]
    )
    suppression_path = resolve(
        output_root, config["outputs"]["suppression"]
    )
    report_path = resolve(output_root, config["outputs"]["report"])
    manifest_path = resolve(output_root, config["outputs"]["manifest"])
    destinations = (
        summary_path, suppression_path, report_path, manifest_path
    )
    existing = [path for path in destinations if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "analysis outputs exist; pass --overwrite: "
            + ", ".join(str(path) for path in existing)
        )

    inputs = {
        name: resolve(PROJECT_ROOT, value)
        for name, value in config["inputs"].items()
    }
    mistral_manifest = load_json(inputs["mistral_manifest"])
    llama_manifest = load_json(inputs["llama_manifest"])
    verify_upstream_manifest(
        mistral_manifest, inputs["mistral_report"]
    )
    verify_upstream_manifest(llama_manifest, inputs["llama_report"])
    mistral = load_json(inputs["mistral_report"])
    llama = load_json(inputs["llama_report"])
    if mistral["model_key"] != "mistral_7b_instruct_v0.2":
        raise ValueError("wrong Mistral report")
    if llama["model_key"] != "llama_3.1_8b_instruct":
        raise ValueError("wrong Llama report")
    qwen = qwen_anchor_report(
        e02a_report=load_json(inputs["qwen_e02a_report"]),
        e02a_replay_records=load_jsonl(inputs["qwen_e02a_replay"]),
    )
    report, rows, suppression_rows = build_cross_model_report(
        qwen_report=qwen,
        mistral_report=mistral,
        llama_report=llama,
    )
    report["analysis_config"] = config["decision_rule"]

    write_csv(rows, summary_path)
    write_csv(suppression_rows, suppression_path)
    write_json(report, report_path)

    provenance = build_source_provenance(
        PROJECT_ROOT,
        config_path,
        implementation_files=ANALYSIS_IMPLEMENTATION_FILES,
    )
    input_paths = list(inputs.values())
    provenance["data_sha256"] = combined_input_hash(input_paths)
    provenance["input_file_sha256"] = {
        name: sha256_file(path) for name, path in inputs.items()
    }
    upstream_outputs = {
        "mistral_compact_raw": Path(
            mistral_manifest["outputs"]["compact_raw"]["path"]
        ),
        "mistral_replay_raw": Path(
            mistral_manifest["outputs"]["replay_raw"]["path"]
        ),
        "mistral_report": inputs["mistral_report"],
        "llama_compact_raw": Path(
            llama_manifest["outputs"]["compact_raw"]["path"]
        ),
        "llama_replay_raw": Path(
            llama_manifest["outputs"]["replay_raw"]["path"]
        ),
        "llama_report": inputs["llama_report"],
        "model_preflight": inputs["model_preflight"],
    }
    write_run_manifest(
        provenance=provenance,
        destination=manifest_path,
        output_files={
            **upstream_outputs,
            "cross_model_summary": summary_path,
            "suppression": suppression_path,
            "report": report_path,
        },
        raw_record_count=(
            mistral["counts"]["target_decisions"]
            + mistral["counts"]["replay_records"]
            + llama["counts"]["target_decisions"]
            + llama["counts"]["replay_records"]
        ),
        status=report["decision"],
        command=[sys.executable, *sys.argv],
        experiment="E02-B",
        extra_metadata={
            "upstream_model_manifests": {
                "mistral": str(inputs["mistral_manifest"]),
                "llama": str(inputs["llama_manifest"]),
            },
            "qwen_anchor_report": str(inputs["qwen_e02a_report"]),
            "model_count": 3,
        },
    )
    print(
        json.dumps(
            {
                "decision": report["decision"],
                "cross_model_relation": report[
                    "cross_model_relation"
                ],
                "summary": rows,
                "outputs": {
                    "summary": str(summary_path),
                    "suppression": str(suppression_path),
                    "report": str(report_path),
                    "manifest": str(manifest_path),
                },
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
