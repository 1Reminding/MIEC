#!/usr/bin/env python
"""Run the full E00-A Micro-POMDP sweep and aggregate its outputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from agentmemory.evaluation.aggregate_e00 import (
    aggregate_records,
    build_sanity_report,
    plot_k_scaling,
    read_jsonl,
    write_sanity_report,
    write_summary_csv,
)
from agentmemory.evaluation.e00_micro import load_config, write_raw_jsonl
from agentmemory.evaluation.provenance import build_source_provenance, write_run_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/e00/micro_pomdp.json",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing raw result file",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="aggregate without importing matplotlib",
    )
    return parser.parse_args()


def resolve_output(root: Path, relative_path: str) -> Path:
    path = Path(relative_path)
    return path if path.is_absolute() else root / path


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_config(config_path)
    provenance = build_source_provenance(PROJECT_ROOT, config_path)
    config["_provenance"] = provenance
    output = config["outputs"]
    output_root = resolve_output(PROJECT_ROOT, output["root"])
    raw_path = resolve_output(output_root, output["raw_file"])
    summary_path = resolve_output(output_root, output["summary_file"])
    sanity_path = resolve_output(output_root, output["sanity_file"])
    figure_path = resolve_output(output_root, output["figure_file"])
    manifest_path = resolve_output(output_root, output["manifest_file"])

    raw_count = write_raw_jsonl(
        config,
        raw_path,
        overwrite=args.overwrite,
    )
    rows = read_jsonl(raw_path)
    summary = aggregate_records(rows)
    write_summary_csv(summary, summary_path)
    report = build_sanity_report(summary, raw_count)
    write_sanity_report(report, sanity_path)
    if not args.skip_plots:
        plot_k_scaling(summary, figure_path)
    write_run_manifest(
        provenance=provenance,
        destination=manifest_path,
        output_files={
            "raw": raw_path,
            "summary": summary_path,
            "sanity": sanity_path,
            "figure": None if args.skip_plots else figure_path,
        },
        raw_record_count=raw_count,
        status=report["status"],
        command=[sys.executable, *sys.argv],
    )

    print(
        json.dumps(
            {
                "status": report["status"],
                "raw_records": raw_count,
                "raw": str(raw_path),
                "summary": str(summary_path),
                "sanity": str(sanity_path),
                "figure": None if args.skip_plots else str(figure_path),
                "manifest": str(manifest_path),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
