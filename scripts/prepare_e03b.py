#!/usr/bin/env python
"""Freeze the E03-B stream selection and generate one Qwen memory per stream."""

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

from agentmemory.agents.local_llm import LocalCausalLM
from agentmemory.evaluation.e03b_toolmaze import (
    load_task_context,
    memory_writer_messages,
    read_jsonl,
    select_one_per_task,
    stable_digest,
    validate_memory,
)
from agentmemory.evaluation.provenance import (
    build_source_provenance,
    sha256_file,
    write_run_manifest,
)
from agentmemory.scripts.run_e02a import (
    combined_input_hash,
    hash_checkpoint,
    write_jsonl,
)


IMPLEMENTATION_FILES = (
    "agents/local_llm.py",
    "agents/candidate_scorer.py",
    "envs/toolmaze_stream.py",
    "evaluation/e03b_toolmaze.py",
    "evaluation/provenance.py",
    "scripts/prepare_e03b.py",
)


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/e03b/protocol.json",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def tokenizer_label_preflight(
    model_path: Path,
    labels: list[str],
) -> dict[str, Any]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
        use_fast=True,
    )
    rendered = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": "Output exactly one label."},
            {"role": "user", "content": "Candidate actions: A, B, C, D"},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    prompt_ids = tokenizer.encode(rendered, add_special_tokens=False)
    token_ids = {}
    for label in labels:
        combined = tokenizer.encode(
            rendered + label,
            add_special_tokens=False,
        )
        if combined[: len(prompt_ids)] != prompt_ids:
            raise ValueError(
                f"{model_path.name}: boundary tokenization changed for {label}"
            )
        token_ids[label] = combined[len(prompt_ids) :]
    lengths = {len(value) for value in token_ids.values()}
    return {
        "model_path": str(model_path),
        "tokenizer_class": type(tokenizer).__name__,
        "label_token_ids": token_ids,
        "equal_token_length": len(lengths) == 1,
        "token_length": next(iter(lengths)) if len(lengths) == 1 else None,
        "status": "PASS" if len(lengths) == 1 else "FAIL",
    }


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("experiment") != "E03-B":
        raise ValueError("invalid E03-B protocol")
    core_path = resolve(config["inputs"]["e03a_core_streams"])
    selection_path = resolve(config["outputs"]["selection"])
    memories_path = resolve(config["outputs"]["memories"])
    manifest_path = resolve(config["outputs"]["selection_manifest"])
    existing = [
        path
        for path in (selection_path, memories_path, manifest_path)
        if path.exists()
    ]
    if existing and not args.overwrite:
        raise FileExistsError(
            "E03-B selection/memory outputs exist; pass --overwrite: "
            + ", ".join(str(path) for path in existing)
        )

    core = read_jsonl(core_path)
    if len(core) != int(config["inputs"]["expected_core_streams"]):
        raise ValueError("E03-A core count changed")
    selected = select_one_per_task(
        core,
        int(config["selection"]["count"]),
    )
    if any(
        not row["forced_evidence_supported"]
        or not row["snapshot_reset_verified"]
        or row["matched_evidence"]["forced"]
        != row["matched_evidence"]["endogenous"]
        for row in selected
    ):
        raise RuntimeError("selected stream violates matched evidence/reset")

    labels = list(config["runtime"]["labels"])
    model_paths = {
        key: Path(value).resolve()
        for key, value in config["models"].items()
        if key in {"qwen", "llama"}
    }
    label_preflight = {
        key: tokenizer_label_preflight(path, labels)
        for key, path in model_paths.items()
    }
    if any(
        item["status"] != "PASS"
        for item in label_preflight.values()
    ):
        raise RuntimeError("candidate label token-length preflight failed")

    toolmaze_root = Path(config["inputs"]["toolmaze_root"]).resolve()
    writer_path = Path(config["models"]["memory_writer"]).resolve()
    backend = LocalCausalLM(
        writer_path,
        device="cuda:0",
        dtype=config["runtime"].get("dtype", "bfloat16"),
        attention_implementation=config["runtime"].get(
            "attention_implementation", "sdpa"
        ),
    )
    memories: list[dict[str, Any]] = []
    for index, stream in enumerate(selected, start=1):
        context = load_task_context(stream, toolmaze_root)
        messages = memory_writer_messages(stream, context)
        print(
            f"[E03-B memory {index}/{len(selected)}] "
            f"{stream['stream_id']}",
            flush=True,
        )
        text = backend.generate(
            messages,
            max_new_tokens=int(config["memory"]["max_new_tokens"]),
        )
        validation = validate_memory(text, stream)
        memories.append(
            {
                "schema_version": 1,
                "experiment": "E03-B",
                "memory_id": stable_digest(
                    "e03b-memory", stream["stream_id"], text
                ),
                "stream_id": stream["stream_id"],
                "base_task_id": stream["base_task_id"],
                "memory_text": text,
                "valid": validation["valid"],
                "validation": validation,
                "writer_model": str(writer_path),
                "writer_messages_sha256": stable_digest(
                    json.dumps(
                        messages,
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                ),
                "writer_generation": {
                    "do_sample": False,
                    "max_new_tokens": int(
                        config["memory"]["max_new_tokens"]
                    ),
                    "generation_count": 1,
                    "repair_or_regeneration": False,
                },
            }
        )

    provenance = build_source_provenance(
        PROJECT_ROOT,
        config_path,
        implementation_files=IMPLEMENTATION_FILES,
    )
    provenance["data_sha256"] = combined_input_hash([core_path])
    provenance["e03a_core_sha256"] = sha256_file(core_path)
    checkpoint_hashes = {}
    checkpoint_files = {}
    for key, path in model_paths.items():
        digest, files = hash_checkpoint(path)
        checkpoint_hashes[key] = digest
        checkpoint_files[key] = files
    provenance["checkpoint_sha256"] = checkpoint_hashes

    write_jsonl(selected, selection_path, overwrite=args.overwrite)
    write_jsonl(memories, memories_path, overwrite=args.overwrite)
    write_run_manifest(
        provenance=provenance,
        destination=manifest_path,
        output_files={
            "selected_streams": selection_path,
            "memories": memories_path,
        },
        raw_record_count=len(selected) + len(memories),
        status="PASS",
        command=[sys.executable, *sys.argv],
        experiment="E03-B-selection-memory",
        extra_metadata={
            "selection_rule": config["selection"]["rule"],
            "selected_stream_count": len(selected),
            "distinct_base_task_count": len(
                {row["base_task_id"] for row in selected}
            ),
            "k_distribution": {
                str(k): sum(row["action_count"] == k for row in selected)
                for k in (3, 4)
            },
            "memory_valid_count": sum(row["valid"] for row in memories),
            "memory_writer_scope_compliant_count": sum(
                row["validation"]["writer_scope_compliant"]
                for row in memories
            ),
            "label_preflight": label_preflight,
            "checkpoint_file_sha256": checkpoint_files,
            "allow_replacement": False,
            "memory_generation_count_per_stream": 1,
        },
    )
    print(
        json.dumps(
            {
                "selected": len(selected),
                "valid_memories": sum(row["valid"] for row in memories),
                "scope_compliant": sum(
                    row["validation"]["writer_scope_compliant"]
                    for row in memories
                ),
                "label_preflight": label_preflight,
                "outputs": {
                    "selection": str(selection_path),
                    "memories": str(memories_path),
                    "manifest": str(manifest_path),
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
