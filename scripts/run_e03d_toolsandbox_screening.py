#!/usr/bin/env python
"""Run one E03-D ToolSandbox no-memory recoverability screen."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from agentmemory.agents.candidate_scorer import CandidateScorer
from agentmemory.agents.local_llm import LocalCausalLM
from agentmemory.evaluation.e03b_toolmaze import read_jsonl
from agentmemory.evaluation.e03d_toolsandbox import (
    aggregate_recoverability,
    deterministic_label_mapping,
    sample_label,
    score_messages,
    stable_uniform,
    target_messages,
)
from agentmemory.evaluation.provenance import sha256_file
from agentmemory.scripts.run_e02a import hash_checkpoint, write_json, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text())
    protocol_path = resolve(config["protocol"])
    protocol = json.loads(protocol_path.read_text())
    candidates_path = resolve(protocol["outputs"]["toolsandbox_candidates"])
    raw_path = resolve(config["outputs"]["recoverability_raw"])
    report_path = resolve(config["outputs"]["recoverability_report"])
    if (raw_path.exists() or report_path.exists()) and not args.overwrite:
        raise FileExistsError("screening outputs exist; pass --overwrite")

    candidates = read_jsonl(candidates_path)
    if len(candidates) > int(protocol["toolsandbox"]["max_candidates"]):
        raise ValueError("candidate cap exceeded")
    model_path = Path(config["model_id"]).resolve()
    checkpoint_digest, checkpoint_files = hash_checkpoint(model_path)
    backend = LocalCausalLM(
        model_path,
        device=config["device"],
        dtype=protocol["runtime"]["dtype"],
        attention_implementation=protocol["runtime"]["attention_implementation"],
    )
    scorer = CandidateScorer(backend, require_equal_token_length=True)
    records = []
    labels = list(protocol["runtime"]["labels"])
    seeds = list(protocol["screening"]["seeds"])
    protocol_seed = int(protocol["protocol_seed"])
    for index, candidate in enumerate(candidates, start=1):
        action_ids = [row["action_id"] for row in candidate["candidate_actions"]]
        active_labels = labels[: len(action_ids)]
        print(
            f"[E03-D {config['model_key']} recoverability "
            f"{index}/{len(candidates)}] {candidate['candidate_id']}",
            flush=True,
        )
        for seed in seeds:
            mapping = deterministic_label_mapping(
                action_ids,
                active_labels,
                model_key=config["model_key"],
                candidate_id=candidate["candidate_id"],
                seed=int(seed),
                protocol_seed=protocol_seed,
            )
            messages = target_messages(candidate, mapping)
            scored = score_messages(scorer, messages, active_labels)
            primary_label = next(
                label for label, action_id in mapping.items() if action_id == "primary"
            )
            uniform = stable_uniform(
                protocol_seed,
                "e03d-target",
                config["model_key"],
                candidate["candidate_id"],
                seed,
            )
            selected_label = sample_label(scored["probabilities"], uniform)
            selected_action = mapping[selected_label]
            records.append(
                {
                    "schema_version": 1,
                    "experiment": "E03-D-ToolSandbox-recoverability",
                    "domain": "ToolSandbox",
                    "model": config["model_key"],
                    "seed": int(seed),
                    "base_scenario": candidate["base_scenario"],
                    "candidate_id": candidate["candidate_id"],
                    "K": candidate["K"],
                    "memory_provided": False,
                    "condition": "TargetRestoredForcedMatchedNoMemory",
                    "no_memory_primary_probability": scored["probabilities"][
                        primary_label
                    ],
                    "primary_selected": selected_action == "primary",
                    "selected_action": selected_action,
                    "selected_label": selected_label,
                    "normalized_utility": candidate["target_action_utilities"][
                        selected_action
                    ],
                    "sampling_uniform": uniform,
                    "label_mapping": mapping,
                    "action_probabilities": {
                        mapping[label]: probability
                        for label, probability in scored["probabilities"].items()
                    },
                    "candidate_token_ids": scored["candidate_token_ids"],
                    "prompt_token_count": scored["prompt_token_count"],
                    "target_recoverable": None,
                    "reset_verified": candidate["reset_verified"],
                    "matched_evidence_verified": candidate[
                        "matched_evidence_verified"
                    ],
                    "restoration_hidden": candidate["restoration_hidden"],
                }
            )
    summaries = aggregate_recoverability(
        records,
        min_primary_selections=int(
            protocol["screening"]["min_primary_selections"]
        ),
        min_mean_utility=float(protocol["screening"]["min_normalized_utility"]),
    )
    by_candidate = {row["candidate_id"]: row for row in summaries}
    for row in records:
        row["target_recoverable"] = by_candidate[row["candidate_id"]][
            "target_recoverable"
        ]
    report = {
        "schema_version": 1,
        "experiment": "E03-D-ToolSandbox-recoverability",
        "status": "PASS",
        "model_key": config["model_key"],
        "candidate_count": len(candidates),
        "record_count": len(records),
        "recoverable_candidate_count": sum(
            row["target_recoverable"] for row in summaries
        ),
        "recoverable_distinct_base_scenarios": len(
            {
                row["base_scenario"]
                for row in summaries
                if row["target_recoverable"]
            }
        ),
        "criteria": protocol["screening"],
        "summaries": summaries,
        "model": backend.metadata(),
        "input_hashes": {
            "config": sha256_file(config_path),
            "protocol": sha256_file(protocol_path),
            "candidates": sha256_file(candidates_path),
            "checkpoint": checkpoint_digest,
            "checkpoint_files": checkpoint_files,
        },
    }
    write_jsonl(records, raw_path, overwrite=args.overwrite)
    write_json(report, report_path)
    print(
        json.dumps(
            {
                "model": config["model_key"],
                "recoverable": report["recoverable_candidate_count"],
                "distinct_base_scenarios": report[
                    "recoverable_distinct_base_scenarios"
                ],
                "records": len(records),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
