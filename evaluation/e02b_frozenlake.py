"""Frozen configuration contract for E02-B."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentmemory.envs.frozenlake_drift import ROUTE_IDS
from agentmemory.evaluation.e02a_frozenlake import COMPACT_CONDITION_IDS


MODEL_PATHS = {
    "mistral_7b_instruct_v0.2": (
        "/mnt/liyang/LLMs/Mistral-7B-Instruct-v0.2"
    ),
    "llama_3.1_8b_instruct": (
        "/mnt/liyang/LLMs/Meta-Llama-3.1-8B-Instruct"
    ),
}


def load_e02b_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if config.get("experiment") != "E02-B":
        raise ValueError("experiment must be E02-B")
    model_key = config.get("model_key")
    if model_key not in MODEL_PATHS:
        raise ValueError(f"unsupported E02-B model_key: {model_key}")
    if config["model"]["model_id"] != MODEL_PATHS[model_key]:
        raise ValueError("model path differs from frozen E02-B path")
    if config["model"].get("local_files_only") is not True:
        raise ValueError("E02-B model loading must be local-only")
    if int(config.get("seed")) != 20260812:
        raise ValueError("E02-B must reuse the E02-A sampling base seed")
    matrix = config["matrix"]
    if matrix.get("drift_type") != "off_support":
        raise ValueError("E02-B is frozen to off_support drift")
    if tuple(matrix.get("conditions", ())) != COMPACT_CONDITION_IDS:
        raise ValueError("E02-B compact conditions differ from E02-A")
    if matrix.get("seeds") != [0, 1, 2]:
        raise ValueError("E02-B formal seeds must be [0,1,2]")
    if int(matrix.get("target_episodes_per_cell")) != 5:
        raise ValueError("E02-B is frozen to five target episodes")
    if tuple(config["scoring"]["candidate_actions"]) != ROUTE_IDS:
        raise ValueError("E02-B candidate actions must be A0/A1")
    if config["scoring"].get("require_equal_token_length") is not True:
        raise ValueError("E02-B requires equal candidate token lengths")
    map_ids = config["data"].get("map_ids")
    if not isinstance(map_ids, list) or len(map_ids) != 6:
        raise ValueError("E02-B requires the six frozen maps")
    return config
