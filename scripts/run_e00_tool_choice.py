#!/usr/bin/env python
"""Run an E00-B local-model tool-choice experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from agentmemory.agents.candidate_scorer import CandidateScorer
from agentmemory.agents.local_llm import LocalCausalLM
from agentmemory.envs.tool_choice_shift import load_instances
from agentmemory.evaluation.e00_tool_choice import (
    build_debug_report, load_tool_choice_config, plot_suppression,
    run_debug_instances, write_jsonl, write_report, write_summary_csv,
)
from agentmemory.evaluation.provenance import (
    build_source_provenance, sha256_file, write_run_manifest,
)


IMPLEMENTATION_FILES = (
    "agents/local_llm.py", "agents/candidate_scorer.py",
    "envs/tool_choice_shift.py", "memory/memory_writer.py",
    "evaluation/e00_tool_choice.py", "evaluation/provenance.py",
    "scripts/run_e00_tool_choice.py",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=PROJECT_ROOT / "configs/e00/tool_choice_debug.json")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def hash_checkpoint(model_path: Path) -> tuple[str, dict[str, str]]:
    names = {
        "config.json", "generation_config.json", "tokenizer.json",
        "tokenizer_config.json", "vocab.json", "merges.txt",
        "model.safetensors.index.json",
    }
    paths = sorted([p for p in model_path.iterdir()
                    if p.name in names or p.suffix == ".safetensors"],
                   key=lambda p: p.name)
    combined = hashlib.sha256()
    hashes: dict[str, str] = {}
    for index, path in enumerate(paths, start=1):
        print(f"[checkpoint hash {index}/{len(paths)}] {path.name}", flush=True)
        digest = sha256_file(path)
        hashes[path.name] = digest
        combined.update(path.name.encode("utf-8") + b"\0"
                        + digest.encode("ascii") + b"\n")
    return combined.hexdigest(), hashes


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_tool_choice_config(config_path)
    data_path = resolve(PROJECT_ROOT, config["data"]["instances_file"])
    model_path = Path(config["model"]["model_id"]).resolve()
    provenance = build_source_provenance(
        PROJECT_ROOT, config_path, implementation_files=IMPLEMENTATION_FILES)
    provenance["data_sha256"] = sha256_file(data_path)
    checkpoint_digest, checkpoint_files = hash_checkpoint(model_path)
    provenance["checkpoint_sha256"] = checkpoint_digest
    instances = load_instances(
        data_path, expected_count=int(config["data"]["expected_instance_count"]))
    backend = LocalCausalLM(
        model_path, device=config["model"]["device"], dtype=config["model"]["dtype"],
        attention_implementation=config["model"]["attention_implementation"])
    scorer = CandidateScorer(
        backend,
        require_equal_token_length=config["scoring"]["require_equal_token_length"])
    records = run_debug_instances(
        config=config, backend=backend, scorer=scorer,
        instances=instances, provenance=provenance)

    output = config["outputs"]
    output_root = resolve(PROJECT_ROOT, output["root"])
    raw_path = resolve(output_root, output["raw_file"])
    summary_path = resolve(output_root, output["summary_file"])
    report_path = resolve(output_root, output["report_file"])
    figure_path = resolve(output_root, output["figure_file"])
    manifest_path = resolve(output_root, output["manifest_file"])
    write_jsonl(records, raw_path, overwrite=args.overwrite)
    write_summary_csv(records, summary_path)
    report = build_debug_report(records)
    write_report(report, report_path)
    plot_suppression(records, figure_path)
    write_run_manifest(
        provenance=provenance, destination=manifest_path,
        output_files={"raw": raw_path, "summary": summary_path,
                      "report": report_path, "figure": figure_path},
        raw_record_count=len(records), status=report["status"],
        command=[sys.executable, *sys.argv], experiment=config["experiment"],
        extra_metadata={
            "model": backend.metadata(),
            "checkpoint_file_sha256": checkpoint_files,
            "data_path": str(data_path),
        })
    print(json.dumps({
        "status": report["status"], "raw": str(raw_path),
        "summary": str(summary_path), "report": str(report_path),
        "figure": str(figure_path), "manifest": str(manifest_path),
    }, indent=2, sort_keys=True))
    return 0 if report["status"] in {"DEBUG_PASS", "PASS"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
