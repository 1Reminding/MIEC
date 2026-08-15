"""Content-hash provenance for reproducible MIEC runs."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


E00A_IMPLEMENTATION_FILES = (
    "envs/micro_pomdp.py",
    "baselines/e00_micro.py",
    "evaluation/e00_micro.py",
    "evaluation/aggregate_e00.py",
    "evaluation/provenance.py",
    "scripts/run_e00_micro.py",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_source_provenance(
    project_root: Path,
    config_path: Path,
    implementation_files: tuple[str, ...] = E00A_IMPLEMENTATION_FILES,
) -> dict[str, Any]:
    source_hashes: dict[str, str] = {}
    implementation_digest = hashlib.sha256()
    for relative in implementation_files:
        path = project_root / relative
        file_digest = sha256_file(path)
        source_hashes[relative] = file_digest
        implementation_digest.update(relative.encode("utf-8"))
        implementation_digest.update(b"\0")
        implementation_digest.update(file_digest.encode("ascii"))
        implementation_digest.update(b"\n")

    return {
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "implementation_sha256": implementation_digest.hexdigest(),
        "source_file_sha256": source_hashes,
    }


def write_run_manifest(
    *,
    provenance: dict[str, Any],
    destination: Path,
    output_files: dict[str, Path | None],
    raw_record_count: int,
    status: str,
    command: list[str],
    experiment: str = "E00-A",
    extra_metadata: dict[str, Any] | None = None,
) -> None:
    hashed_outputs: dict[str, dict[str, Any] | None] = {}
    for name, path in output_files.items():
        if path is None:
            hashed_outputs[name] = None
        else:
            hashed_outputs[name] = {
                "path": str(path),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }

    manifest = {
        "schema_version": 1,
        "experiment": experiment,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "raw_record_count": raw_record_count,
        "command": command,
        "python": {
            "version": sys.version,
            "platform": platform.platform(),
        },
        **provenance,
        "outputs": hashed_outputs,
    }
    manifest.update(extra_metadata or {})
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
