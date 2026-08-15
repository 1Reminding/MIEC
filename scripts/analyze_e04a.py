#!/usr/bin/env python
"""Aggregate E04-A formal records, evaluate gates, and write frozen outputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from agentmemory.evaluation.e04a_metrics import build_pair_rows, build_report
from agentmemory.evaluation.e04a_toolsandbox import read_jsonl
from agentmemory.evaluation.provenance import build_source_provenance, sha256_file, write_run_manifest
from agentmemory.scripts.run_e02a import combined_input_hash, write_csv, write_json


IMPLEMENTATION_FILES = (
    "evaluation/e04a_toolsandbox.py", "evaluation/e04a_metrics.py",
    "scripts/run_e04a_model.py", "scripts/analyze_e04a.py",
)


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/e04a/analyze.json")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text())
    protocol_path = resolve(config["protocol"])
    protocol = json.loads(protocol_path.read_text())
    scenarios_path = resolve(protocol["outputs"]["scenarios"])
    memories_path = resolve(protocol["outputs"]["memories"])
    raw_paths = {model: resolve(path) for model, path in config["model_raw_files"].items()}
    model_manifests = {model: resolve(path) for model, path in config["model_manifest_files"].items()}
    output_paths = {
        "report": resolve(protocol["outputs"]["report"]),
        "scenario_summary": resolve(protocol["outputs"]["scenario_summary"]),
        "decision_footprint": resolve(protocol["outputs"]["decision_footprint"]),
        "manifest": resolve(protocol["outputs"]["manifest"]),
    }
    if any(path.exists() for path in output_paths.values()) and not args.overwrite:
        raise FileExistsError("E04-A aggregate outputs exist; pass --overwrite")
    records = [row for path in raw_paths.values() for row in read_jsonl(path)]
    scenarios = read_jsonl(scenarios_path)
    memories = read_jsonl(memories_path)
    expected = 2 * 15 * 3 * (2 * 5 + 3 * 5)
    if len(records) != expected:
        raise RuntimeError(f"expected {expected} formal records, got {len(records)}")
    for model, path in model_manifests.items():
        manifest = json.loads(path.read_text())
        if manifest["status"] != "COMPLETE" or manifest["outputs"]["raw"]["sha256"] != sha256_file(raw_paths[model]):
            raise RuntimeError(f"invalid formal model manifest: {model}")
    pairs = build_pair_rows(records, scenarios, memories, int(protocol["runtime"]["censored_time"]))
    report = build_report(records, pairs, protocol)
    footprint = [
        {
            "model": row["model"], "scenario_id": row["candidate_id"],
            "base_scenario": row["base_scenario"], "seed": row["seed"],
            "episode": row["episode"], "source_positive": row["source_positive"],
            "history_sha256": sha256_file_from_value(row["prompt_visible_history"]),
            "action_probs_plus_memory": json.dumps(row["action_probs_plus_memory"], sort_keys=True),
            "action_probs_minus_memory": json.dumps(row["action_probs_minus_memory"], sort_keys=True),
            "suppression_vector": json.dumps(row["suppression_vector"], sort_keys=True),
            "s_delta": row["s_delta"], "chosen_action": row["chosen_action"],
        }
        for row in records
        if row["phase"] == "target" and row["condition"] == "C" and row["s_delta"] is not None
    ]
    write_csv(pairs, output_paths["scenario_summary"])
    write_csv(footprint, output_paths["decision_footprint"])
    write_json(report, output_paths["report"])
    inputs = [protocol_path, scenarios_path, memories_path, *raw_paths.values(), *model_manifests.values()]
    provenance = build_source_provenance(PROJECT_ROOT, config_path, implementation_files=IMPLEMENTATION_FILES)
    provenance["data_sha256"] = combined_input_hash(inputs)
    provenance["input_file_sha256"] = {str(path): sha256_file(path) for path in inputs}
    write_run_manifest(
        provenance=provenance,
        destination=output_paths["manifest"],
        output_files={
            "qwen_raw": raw_paths["qwen"], "llama_raw": raw_paths["llama"],
            "report": output_paths["report"], "scenario_summary": output_paths["scenario_summary"],
            "decision_footprint": output_paths["decision_footprint"],
        },
        raw_record_count=len(records), status="COMPLETE", command=[sys.executable, *sys.argv],
        experiment="E04-A", extra_metadata={"decision": report["decision"], "gates": report["gates"]},
    )
    print(json.dumps({"decision": report["decision"], "counts": report["counts"], "gates": report["gates"], "by_model": report["by_model_source_positive_core"]}, indent=2))
    return 0


def sha256_file_from_value(value: object) -> str:
    import hashlib
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
