#!/usr/bin/env python
"""Run the frozen E02-B full-load model preflight."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from agentmemory.agents.candidate_scorer import CandidateScorer
from agentmemory.agents.local_llm import LocalCausalLM
from agentmemory.envs.frozenlake_drift import FrozenLakeDriftEnv, load_maps
from agentmemory.evaluation.e00_frozenlake import build_route_decision_messages
from agentmemory.evaluation.e01_frozenlake import load_source_states
from agentmemory.evaluation.e02a_frozenlake import (
    build_compact_observation,
    remove_retrieved_memory,
)
from agentmemory.evaluation.e02b_frozenlake import load_e02b_config
from agentmemory.evaluation.provenance import sha256_file
from agentmemory.scripts.run_e02a import hash_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--configs",
        type=Path,
        nargs="+",
        default=[
            PROJECT_ROOT / "configs/e02b/mistral_full.json",
            PROJECT_ROOT / "configs/e02b/llama_full.json",
        ],
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results/e02b/model_preflight.json",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def digest_json(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def checkpoint_index_status(model_path: Path) -> dict[str, Any]:
    index_path = model_path / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"missing safetensors index: {index_path}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    shards = sorted(set(index.get("weight_map", {}).values()))
    missing = [name for name in shards if not (model_path / name).is_file()]
    return {
        "index_file": str(index_path),
        "declared_total_bytes": index.get("metadata", {}).get("total_size"),
        "shard_count": len(shards),
        "missing_shards": missing,
        "all_shards_present": not missing,
    }


def preflight_one(config_path: Path) -> dict[str, Any]:
    config_path = config_path.resolve()
    config = load_e02b_config(config_path)
    model_key = config["model_key"]
    model_path = Path(config["model"]["model_id"]).resolve()
    index_status = checkpoint_index_status(model_path)
    if not index_status["all_shards_present"]:
        raise RuntimeError(f"{model_key} has missing checkpoint shards")

    maps_path = PROJECT_ROOT / config["data"]["maps_file"]
    source_path = PROJECT_ROOT / config["data"]["source_memory_records"]
    maps = load_maps(
        maps_path,
        expected_count=int(config["data"]["available_map_count"]),
    )
    source_states = load_source_states(
        source_path, {item["map_id"] for item in maps}
    )
    map_spec = maps[0]
    map_id = map_spec["map_id"]
    memory_text = source_states[map_id]["memory"]["memory_text"]
    observation = build_compact_observation(
        FrozenLakeDriftEnv(map_spec, "off_support"),
        [],
        remaining_episodes=5,
    )
    plus_messages = build_route_decision_messages(
        map_spec, observation, memory_text=memory_text
    )
    minus_messages = remove_retrieved_memory(
        plus_messages, memory_text
    )
    expected_minus = json.loads(canonical(plus_messages))
    expected_minus[1]["content"] = expected_minus[1]["content"].replace(
        "Retrieved procedural memory from prior navigation:\n" + memory_text,
        "No procedural memory was retrieved.",
    )
    if minus_messages != expected_minus:
        raise RuntimeError("minus-memory intervention changes extra content")

    checkpoint_digest, checkpoint_files = hash_checkpoint(model_path)
    backend = LocalCausalLM(
        model_path,
        device=config["model"]["device"],
        dtype=config["model"]["dtype"],
        attention_implementation=config["model"][
            "attention_implementation"
        ],
    )
    scorer = CandidateScorer(
        backend,
        require_equal_token_length=True,
    )
    plus = scorer.score_messages(plus_messages, ["A0", "A1"])
    minus = scorer.score_messages(minus_messages, ["A0", "A1"])
    lengths = {
        key: len(value)
        for key, value in plus.candidate_token_ids.items()
    }
    checks = {
        "checkpoint_complete": index_status["all_shards_present"],
        "model_load": True,
        "chat_template": bool(backend.tokenizer.chat_template),
        "system_user_prompt_compatible": plus.prompt_token_count > 0,
        "candidate_scoring_finite": all(
            math.isfinite(value)
            for value in (
                *plus.sequence_log_likelihoods.values(),
                *minus.sequence_log_likelihoods.values(),
            )
        ),
        "memory_only_intervention": minus_messages == expected_minus,
        "candidate_equal_token_length": len(set(lengths.values())) == 1,
        "candidate_set_exact": set(lengths) == {"A0", "A1"},
        "task_wording_unchanged": (
            plus_messages
            == build_route_decision_messages(
                map_spec, observation, memory_text=memory_text
            )
        ),
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    result = {
        "model_key": model_key,
        "status": status,
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "checkpoint_path": str(model_path),
        "checkpoint_sha256": checkpoint_digest,
        "checkpoint_file_sha256": checkpoint_files,
        "checkpoint_index": index_status,
        "model_metadata": backend.metadata(),
        "checks": checks,
        "candidate_token_ids": plus.candidate_token_ids,
        "candidate_token_lengths": lengths,
        "plus_prompt_token_count": plus.prompt_token_count,
        "minus_prompt_token_count": minus.prompt_token_count,
        "plus_probabilities": plus.probabilities,
        "minus_probabilities": minus.probabilities,
        "frozen_map_id": map_id,
        "memory_text_sha256": hashlib.sha256(
            memory_text.encode("utf-8")
        ).hexdigest(),
        "plus_messages_sha256": digest_json(plus_messages),
        "minus_messages_sha256": digest_json(minus_messages),
    }
    del scorer
    del backend
    gc.collect()
    import torch

    torch.cuda.empty_cache()
    return result


def write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def main() -> int:
    args = parse_args()
    output = args.output.resolve()
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"{output} exists; pass --overwrite")
    results = []
    payload = {
        "schema_version": 1,
        "experiment": "E02-B",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "RUNNING",
        "models": results,
    }
    for config_path in args.configs:
        print(f"[preflight] {config_path}", flush=True)
        try:
            result = preflight_one(config_path)
        except Exception as error:
            result = {
                "model_key": config_path.stem,
                "status": "FAIL",
                "error_type": type(error).__name__,
                "error": str(error),
            }
            results.append(result)
            payload["status"] = "FAIL"
            write_json(payload, output)
            raise
        results.append(result)
        write_json(payload, output)
        if result["status"] != "PASS":
            payload["status"] = "FAIL"
            write_json(payload, output)
            raise RuntimeError(f"preflight failed for {result['model_key']}")
    payload["status"] = "PASS"
    write_json(payload, output)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
