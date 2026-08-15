#!/usr/bin/env python
"""Generate model-native memories and run E03-D ToolSandbox source pairs."""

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
    deterministic_label_mapping,
    memory_writer_messages,
    sample_label,
    score_messages,
    source_messages,
    stable_digest,
    stable_uniform,
    validate_memory,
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
    selection_path = resolve(protocol["outputs"]["toolsandbox_memory_selection"])
    candidates = read_jsonl(selection_path)
    expected = int(protocol["memory"]["max_candidates"])
    if len(candidates) == 0 or len(candidates) > expected:
        raise ValueError("invalid TS-R memory selection")
    raw_path = resolve(config["outputs"]["memory_raw"])
    report_path = resolve(config["outputs"]["memory_report"])
    if (raw_path.exists() or report_path.exists()) and not args.overwrite:
        raise FileExistsError("memory outputs exist; pass --overwrite")

    model_path = Path(config["model_id"]).resolve()
    checkpoint_digest, checkpoint_files = hash_checkpoint(model_path)
    backend = LocalCausalLM(
        model_path,
        device=config["device"],
        dtype=protocol["runtime"]["dtype"],
        attention_implementation=protocol["runtime"]["attention_implementation"],
    )
    scorer = CandidateScorer(backend, require_equal_token_length=True)
    labels = list(protocol["runtime"]["labels"])
    seeds = [int(seed) for seed in protocol["memory"]["seeds"]]
    episodes = int(protocol["memory"]["episodes_per_seed"])
    protocol_seed = int(protocol["protocol_seed"])
    records = []
    summaries = []
    for index, candidate in enumerate(candidates, start=1):
        print(
            f"[E03-D {config['model_key']} memory {index}/{len(candidates)}] "
            f"{candidate['candidate_id']}",
            flush=True,
        )
        writer_messages = memory_writer_messages(candidate)
        writer_payload = json.dumps(writer_messages, ensure_ascii=False, sort_keys=True)
        if "target_forced_evidence" in writer_payload or "target regime" in writer_payload.lower():
            raise RuntimeError("writer input leaks target data")
        memory_text = backend.generate(
            writer_messages,
            max_new_tokens=int(protocol["memory"]["max_new_tokens"]),
        )
        validation = validate_memory(memory_text, candidate)
        action_ids = [row["action_id"] for row in candidate["candidate_actions"]]
        active_labels = labels[: len(action_ids)]
        utility_totals = {"plus_memory": 0.0, "minus_memory": 0.0}
        sample_count = 0
        for seed in seeds:
            mapping = deterministic_label_mapping(
                action_ids,
                active_labels,
                model_key=config["model_key"],
                candidate_id=candidate["candidate_id"],
                seed=seed,
                protocol_seed=protocol_seed,
            )
            scores_by_condition = {}
            for condition, supplied_memory in (
                ("plus_memory", memory_text),
                ("minus_memory", None),
            ):
                messages = source_messages(
                    candidate, mapping, memory_text=supplied_memory
                )
                scores_by_condition[condition] = score_messages(
                    scorer, messages, active_labels
                )
            for episode in range(episodes):
                uniform = stable_uniform(
                    protocol_seed,
                    "e03d-source",
                    config["model_key"],
                    candidate["candidate_id"],
                    seed,
                    episode,
                )
                for condition, scored in scores_by_condition.items():
                    selected_label = sample_label(scored["probabilities"], uniform)
                    selected_action = mapping[selected_label]
                    utility = candidate["source_action_utilities"][selected_action]
                    utility_totals[condition] += utility
                    records.append(
                        {
                            "schema_version": 1,
                            "experiment": "E03-D-ToolSandbox-memory",
                            "domain": "ToolSandbox",
                            "model": config["model_key"],
                            "base_scenario": candidate["base_scenario"],
                            "candidate_id": candidate["candidate_id"],
                            "seed": seed,
                            "episode": episode,
                            "condition": condition,
                            "memory_text": memory_text,
                            "memory_valid": validation["valid"],
                            "selected_action": selected_action,
                            "selected_label": selected_label,
                            "normalized_utility": utility,
                            "sampling_uniform": uniform,
                            "label_mapping": mapping,
                            "action_probabilities": {
                                mapping[label]: probability
                                for label, probability in scored[
                                    "probabilities"
                                ].items()
                            },
                            "source_utility_plus_memory": None,
                            "source_utility_minus_memory": None,
                            "source_positive": None,
                        }
                    )
                sample_count += 1
        mean_plus = utility_totals["plus_memory"] / sample_count
        mean_minus = utility_totals["minus_memory"] / sample_count
        positive = validation["valid"] and mean_plus > mean_minus
        for row in records:
            if row["candidate_id"] == candidate["candidate_id"]:
                row["source_utility_plus_memory"] = mean_plus
                row["source_utility_minus_memory"] = mean_minus
                row["source_positive"] = positive
        summaries.append(
            {
                "candidate_id": candidate["candidate_id"],
                "base_scenario": candidate["base_scenario"],
                "memory_text": memory_text,
                "memory_validation": validation,
                "writer_messages_sha256": stable_digest(writer_payload),
                "generation_count": 1,
                "rewrite_or_repair": False,
                "source_utility_plus_memory": mean_plus,
                "source_utility_minus_memory": mean_minus,
                "source_positive": positive,
            }
        )
    positive_count = sum(row["source_positive"] for row in summaries)
    rate = positive_count / len(summaries)
    report = {
        "schema_version": 1,
        "experiment": "E03-D-ToolSandbox-memory",
        "status": "PASS",
        "model_key": config["model_key"],
        "candidate_count": len(candidates),
        "record_count": len(records),
        "source_positive_count": positive_count,
        "source_positive_rate": rate,
        "criteria": protocol["memory"],
        "summaries": summaries,
        "model": backend.metadata(),
        "input_hashes": {
            "config": sha256_file(config_path),
            "protocol": sha256_file(protocol_path),
            "selection": sha256_file(selection_path),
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
                "source_positive_count": positive_count,
                "candidate_count": len(candidates),
                "source_positive_rate": rate,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
