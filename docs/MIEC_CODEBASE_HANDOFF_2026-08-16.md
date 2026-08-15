# MIEC Codebase Handoff

**Snapshot date:** 2026-08-16  
**Scope:** engineering state only. This file records code, data, environment, provenance, and regeneration paths. It does not define paper claims or interpret experimental results.

## 1. Roots and Git state

- Workspace root: `/mnt/liyang/xingqinghua`
- Project root: `/mnt/liyang/xingqinghua/agentmemory`
- External ToolMaze checkout/data: `/mnt/liyang/xingqinghua/ToolMaze`
- External ToolSandbox checkout: `/mnt/liyang/ToolSandbox`
- External checkpoints are not stored inside `agentmemory`.

`agentmemory` is an independent Git repository on branch `main` with remote
`https://github.com/1Reminding/MIEC.git`. Its public index contains source,
configs, frozen inputs, aggregate reports, manifests, and figures. It excludes
model weights and the large/noncanonical `results/**/raw/`, `debug/`,
`preflight/`, and `results/e03c/screening/*.jsonl` artifacts; those remain on
the experiment server.

The parent Git repository is `/mnt/liyang/xingqinghua`, currently at commit
`4b14e51` on `main`. Because `agentmemory` is a nested repository and ToolMaze
is external data/code, the parent repository does not version either project.
ToolSandbox is also a separate Git checkout with its own fixed commit.

Before the independent `agentmemory` repository was initialized, the parent
status was:

```text
?? ToolMaze/
?? agentmemory/
```

Reproducibility for E00–E07 is carried by the independent repository plus the
per-run source/config/data/checkpoint hashes in the manifests and reports
listed below.

## 2. Current directory structure

```text
agentmemory/
├── agents/                 # local causal-LM wrapper and constrained candidate scorer
├── baselines/              # no-memory, audit, oracle and E00 baseline implementations
├── configs/
│   ├── e00/ ... e07/       # frozen/debug/formal protocol and run configs
├── data/
│   ├── e00/                # FrozenLake maps and tool-choice instances
│   ├── e03a/ e03b/ e03c/  # ToolMaze generated/selected pools
│   ├── e04a/ e05a/         # ToolSandbox selected scenarios, memories, contracts
│   └── e07/                # exclusions, structural holdout and native memories
├── docs/                   # execution specs, stage reports, environment and handoff docs
├── envs/                   # controlled environment/evidence serializers
├── evaluation/             # stage environments, metrics and provenance helpers
├── memory/                 # procedural-memory writer/schema and oracle revocation
├── results/
│   ├── e00/ ... e07/       # local raw logs plus public aggregates, figures and manifests
├── scripts/                # preparation, model run, finalization, freeze and analysis CLIs
├── tests/                  # unittest regression suite
├── MIEC_MASTER_v1.7_0815.md
├── README.md
├── requirements.txt
├── requirements-lock.txt
└── requirements-toolsandbox-lock.txt
```

Files ending in `.orig`, `data/e07/preflight/`, and `results/e07/preflight/` are archived backups/preflight artifacts. They are not canonical formal inputs unless a manifest explicitly references them and are not tracked in the public repository. Python `__pycache__/` directories are generated artifacts and are also excluded.

## 3. Model checkpoints

| Model | Local path | Combined checkpoint SHA-256 | Canonical hash record |
|---|---|---|---|
| Qwen2.5-7B-Instruct | `/mnt/dev-file/ckpt/Qwen2.5-7B-Instruct` | `9739ca809e78d9ae3c0f7662552070f1a9117b2720309af13559951ff88ab53b` | `results/e07/aggregate/e07_formal_freeze_manifest.json` |
| Meta-Llama-3.1-8B-Instruct | `/mnt/liyang/LLMs/Meta-Llama-3.1-8B-Instruct` | `b922f35e2d11433e7d1f49abae49e318d07e403632582f814895374295b85ac5` | `results/e07/aggregate/e07_formal_freeze_manifest.json` |
| Mistral-7B-Instruct-v0.2 | `/mnt/liyang/LLMs/Mistral-7B-Instruct-v0.2` | `b94dc2351a6dd2928865ef54662358126dab11812a9c5568092805055be18b18` | `results/e02b/model_preflight.json` |

The cited files also contain per-file hashes for configs, tokenizers, model indexes and every safetensors shard. All three checkpoint directories existed at handoff time.

## 4. Python environments and external benchmarks

### Main project

- Conda environment: `miec`
- Python: `3.11.15`
- Direct dependencies: `requirements.txt`
- Resolved environment snapshot: `requirements-lock.txt`
- Current model runs use local files only; model download is not part of a run.

Historical E00–E02 configs still contain `"conda_env": "spec"`. This is frozen metadata from the original runs; do not edit it in place. The current project-owned runtime is `miec`, and the shell command determines the actual environment used.

### ToolSandbox

- Checkout: `/mnt/liyang/ToolSandbox`
- Git commit: `165848b9a78cead7ca7fe7c89c688b58e6501219`
- Conda environment: `miec-toolsandbox`
- Python: `3.9.25`
- Installed package: `tool_sandbox==0.0.1`
- Resolved snapshot: `requirements-toolsandbox-lock.txt`
- Environment/hash report: `results/e03d/toolsandbox/environment_report.json`

### ToolMaze

- Local root used by E03-A/B/C: `/mnt/liyang/xingqinghua/ToolMaze`
- The exact path is frozen in `configs/e03a/toolmaze_stream.json`, `configs/e03b/protocol.json`, and `configs/e03c/protocol.json`.
- Like `agentmemory`, this directory is currently untracked by the parent Git repository.

## 5. E00–E07 implementation and results map

All paths in this section are relative to `/mnt/liyang/xingqinghua/agentmemory`.

| Stage | Key entry scripts | Core implementation | Result roots / canonical aggregate |
|---|---|---|---|
| E00 | `scripts/run_e00_micro.py`; `run_e00_tool_choice.py`; `run_e00_frozenlake.py`; `analyze_e00_tool_choice.py`; `finalize_e00.py` | `evaluation/e00_micro.py`; `e00_tool_choice.py`; `e00_frozenlake.py`; `aggregate_e00.py` | `results/e00/raw/`; `results/e00/aggregate/e00_final_decision.json`; `e00_final_manifest.json`; figures directly under `results/e00/` |
| E01 | `scripts/run_e01_frozenlake.py` | `evaluation/e01_frozenlake.py`; `e01_metrics.py` | `results/e01/raw/e01_full_records.jsonl`; `results/e01/aggregate/e01_full_report.json`; `e01_full_manifest.json` |
| E02-A | `scripts/run_e02a.py` | `evaluation/e02a_frozenlake.py`; `e02a_metrics.py` | `results/e02a/raw/`; `results/e02a/aggregate/e02a_report.json`; `e02a_manifest.json` |
| E02-B | `scripts/run_e02b_preflight.py`; `run_e02b_model.py`; `analyze_e02b.py` | `evaluation/e02b_frozenlake.py`; `e02b_metrics.py` | `results/e02b/raw/`; `results/e02b/aggregate/e02b_report.json`; per-model and aggregate manifests |
| E03-A | `scripts/run_e03a_toolmaze.py` | `evaluation/e03a_toolmaze.py`; `envs/toolmaze_stream.py` | `results/e03a/aggregate/e03a_report.json`; `e03a_manifest.json`; generated pools in `data/e03a/` |
| E03-B | `scripts/prepare_e03b.py`; `run_e03b_model.py`; `analyze_e03b.py` | `evaluation/e03b_toolmaze.py`; `e03b_metrics.py` | `results/e03b/raw/`; `results/e03b/aggregate/e03b_report.json`; selection/per-model/aggregate manifests |
| E03-C | `scripts/prepare_e03c_pool.py`; `run_e03c_screening.py`; `finalize_e03c_screening.py` | `evaluation/e03c_toolmaze.py` | `results/e03c/screening/`; `results/e03c/aggregate/e03c_screening_report.json`; `e03c_selection_manifest.json` |
| E03-D | `scripts/prepare_e03d_toolsandbox.py`; `run_e03d_toolsandbox_screening.py`; `finalize_e03d_toolsandbox_recoverability.py`; `run_e03d_toolsandbox_memory.py`; `finalize_e03d_toolsandbox_memory.py` | `evaluation/e03d_toolsandbox.py` | `results/e03d/toolsandbox/`; `results/e03d/aggregate/e03d_report.json`; environment/screening/memory reports |
| E04-A | `scripts/prepare_e04a_selection.py`; `prepare_e04a_memories.py`; `finalize_e04a_memories.py`; `freeze_e04a_formal.py`; `run_e04a_model.py`; `analyze_e04a.py` | `evaluation/e04a_toolsandbox.py`; `e04a_metrics.py` | `results/e04a/raw/`; `results/e04a/aggregate/e04a_report.json`; formal freeze and per-model/aggregate manifests |
| E05-A | `scripts/prepare_e05a_contracts.py`; `freeze_e05a_formal.py`; `run_e05a_model.py`; `analyze_e05a.py` | `evaluation/e05a_toolsandbox.py`; `e05a_metrics.py` | `results/e05a/raw/`; `results/e05a/aggregate/e05a_report.json`; formal freeze and per-model/aggregate manifests |
| E06-A | `scripts/freeze_e06a_formal.py`; `run_e06a_model.py`; `analyze_e06a.py` | `evaluation/e06a_toolsandbox.py`; `e06a_metrics.py` | `results/e06a/raw/`; `results/e06a/aggregate/e06a_report.json`; `results/e06a/figures/`; correction/freeze/run manifests |
| E07 | `scripts/prepare_e07_exclusions.py`; `prepare_e07_holdout.py`; `generate_e07_memories.py`; `finalize_e07_memories.py`; `freeze_e07_formal.py`; `run_e07_model.py`; `analyze_e07.py` | `evaluation/e07_toolsandbox.py`; `e07_metrics.py` | `results/e07/raw/`; `results/e07/aggregate/e07_report.json`; `results/e07/figures/`; selection/memory/freeze/per-model/aggregate manifests |

E03-C stopped after screening. Its config-declared `e03c_model_native_memories.jsonl`, memory manifest and formal target outputs were not generated; the actual terminal artifact is `results/e03c/aggregate/e03c_selection_manifest.json` with `status: R1_FAIL_STOP`.

## 6. Frozen scenarios, maps, memories and contracts

| Used by | Canonical frozen assets | Binding provenance |
|---|---|---|
| E00 | `data/e00/frozenlake_formal_maps.json`; `frozenlake_debug_maps.json`; `tool_choice_full_instances.json`; `tool_choice_debug_instances.json` | E00 run manifests under `results/e00/aggregate/` |
| E01 / E02-A / E02-B | E00 formal maps plus `results/e00/raw/e00c_full_records.jsonl`; convenience export `results/e01/aggregate/e01_source_memories.json` | E01/E02 per-run manifests; E02-B model preflight and per-model manifests |
| E03-A | `data/e03a/toolmaze_stream_candidates.jsonl`; `toolmaze_core_streams.jsonl`; `toolmaze_reserve_streams.jsonl`; `toolmaze_rejections.jsonl` | `results/e03a/aggregate/e03a_manifest.json` |
| E03-B | `data/e03b/e03b_selected_streams.jsonl`; `e03b_memories.jsonl` | `results/e03b/aggregate/e03b_selection_manifest.json`; per-model and aggregate manifests |
| E03-C | `data/e03c/e03c_untouched_streams.jsonl`; `e03c_recoverable_streams.jsonl` | `results/e03c/aggregate/e03c_pool_manifest.json`; `e03c_selection_manifest.json` |
| E03-D | `results/e03d/toolsandbox/candidates.jsonl`; `common_recoverable.jsonl`; `memory_selection.jsonl`; Qwen/Llama memory records | ToolSandbox environment, recoverability and memory reports under `results/e03d/toolsandbox/` |
| E04-A | `data/e04a/e04a_scenarios.jsonl`; combined and per-model `e04a_*_memories.jsonl` | `e04a_selection_manifest.json`; `e04a_memory_manifest.json`; `e04a_formal_freeze_manifest.json` |
| E05-A | Reuses E04-A scenarios/memories; adds `data/e05a/e05a_oracle_contracts.jsonl` | `e05a_contract_report.json`; `e05a_formal_freeze_manifest.json` |
| E06-A | Reuses E04-A scenarios/memories and E04/E05 raw baselines; no new scenario file | `e06a_formal_freeze_manifest.json`; `e06a_analysis_correction_manifest.json` |
| E07 | `data/e07/e07_prior_llm_use_exclusions.json`; `e07_candidates.jsonl`; `e07_scenarios.jsonl`; combined and per-model `e07_*_memories.jsonl`; `e07_rejections.jsonl` | `e07_selection_manifest.json`; `e07_memory_manifest.json`; `e07_formal_freeze_manifest.json` |

For E07, `e07_candidates.jsonl` and `e07_scenarios.jsonl` are identical frozen 20-row selections and have SHA-256 `d8de1e61180b917e149e32855c64153f407cf47e777ababfbaf8c2aa11ccd1b8`. The combined memory file has 40 generated model-scenario records, of which 39 are valid; invalid rows remain present and frozen.

## 7. Table and figure generation

### Generator ownership

- E00-A figure: `scripts/run_e00_micro.py` via `evaluation/aggregate_e00.py`.
- E00-B primary suppression figure: `scripts/run_e00_tool_choice.py`.
- E00-B diagnostic SVGs: `scripts/analyze_e00_tool_choice.py` from the frozen raw JSONL.
- E00-C evidence/trigger SVGs: `scripts/run_e00_frozenlake.py`.
- E01 and E02-A have no separate aggregate-only CLI; their run scripts write raw, CSV, report and manifest together.
- E02-B tables/report: `scripts/analyze_e02b.py`.
- E03-B tables/report: `scripts/analyze_e03b.py`.
- E03-C screening tables/report: `scripts/finalize_e03c_screening.py`.
- E03-D aggregate reports: the two `finalize_e03d_toolsandbox_*.py` scripts.
- E04-A tables/report: `scripts/analyze_e04a.py`.
- E05-A tables/report: `scripts/analyze_e05a.py`.
- E06-A CSVs plus three PNG/PDF figure pairs: `scripts/analyze_e06a.py`.
- E07 CSVs plus four PNG/PDF figure pairs: `scripts/analyze_e07.py`.

### Canonical aggregate commands

Run from `/mnt/liyang/xingqinghua` in `miec`:

```bash
# E00-B diagnostic figures from existing formal raw data
conda run -n miec python -m agentmemory.scripts.analyze_e00_tool_choice \
  --raw agentmemory/results/e00/raw/e00b_full_records.jsonl \
  --config agentmemory/configs/e00/tool_choice_full.json \
  --output-root agentmemory/results/e00

# E02-B
conda run -n miec python -m agentmemory.scripts.analyze_e02b \
  --config agentmemory/configs/e02b/analyze.json --overwrite

# E03-B
conda run -n miec python -m agentmemory.scripts.analyze_e03b \
  --config agentmemory/configs/e03b/analyze.json --overwrite

# E03-C screening finalization
conda run -n miec python -m agentmemory.scripts.finalize_e03c_screening \
  --config agentmemory/configs/e03c/protocol.json --overwrite

# E03-D recoverability and memory aggregates
conda run -n miec python -m agentmemory.scripts.finalize_e03d_toolsandbox_recoverability \
  --protocol agentmemory/configs/e03d/protocol.json --overwrite
conda run -n miec python -m agentmemory.scripts.finalize_e03d_toolsandbox_memory \
  --protocol agentmemory/configs/e03d/protocol.json --overwrite

# E04-A
conda run -n miec python -m agentmemory.scripts.analyze_e04a \
  --config agentmemory/configs/e04a/analyze.json --overwrite

# E05-A
conda run -n miec python -m agentmemory.scripts.analyze_e05a \
  --protocol agentmemory/configs/e05a/protocol.json --overwrite

# E06-A: regenerates current corrected CSV/report/PNG/PDF outputs
conda run -n miec python -m agentmemory.scripts.analyze_e06a \
  --protocol agentmemory/configs/e06a/protocol.json --overwrite
```

`--overwrite` replaces current aggregate files and updates their manifests. It should only be used when intentionally rebuilding the canonical outputs from unchanged raw inputs.

E07 analysis is deliberately single-shot and has no `--overwrite` option:

```bash
conda run -n miec python -m agentmemory.scripts.analyze_e07 \
  --protocol agentmemory/configs/e07/protocol.json
```

The command refuses to run while the current E07 aggregate outputs exist. To verify regeneration without altering the canonical record, run it in a disposable copy of `agentmemory` containing the same raw/frozen inputs and checkpoints. Do not delete or overwrite the canonical E07 aggregate, figure, freeze or manifest files merely to regenerate a display copy.

Re-running E00-A, the primary E00-B plot, E00-C, E01 or E02-A invokes model/environment execution rather than aggregate-only rendering. Their canonical configs are under `configs/e00/`, `configs/e01/`, and `configs/e02a/`; use a disposable output copy unless a formal rerun is intended.

## 8. E06 comparator correction provenance

Canonical correction record:

`results/e06a/aggregate/e06a_analysis_correction_manifest.json`

Recorded facts:

- Status: `PASS_ANALYSIS_ONLY_CORRECTION`.
- No model rerun; raw records, configs, gates and final decision were unchanged.
- The initial E06 aggregate compared reused E05 B2/B3 no-drift outcomes with E04 empty-history Static Memory.
- The corrected comparator is the exact E05 paired sequential no-audit shadow for E05 no-drift rows.
- Affected implementation: `evaluation/e06a_metrics.py`; current aggregation entry point: `scripts/analyze_e06a.py`.
- Pre-correction metrics SHA-256: `9aaf4d9a22e4478a096046b00c48b6dbeec49d0b31e83125d1f75557df1474b0`.
- Post-correction metrics SHA-256: `1e9e6d6795c09c92f3e25d9bbbc2efd217790371fa7c5e9c1b4019a52cd51aec`.
- Post-correction analyzer SHA-256: `3ae1569858032574a46c380838929b711e44c983cb7aaf7cc41d9fa3d54f366e`.
- Pre/post report hashes and the changed comparator value are stored in the correction manifest.

The formal model-run freeze remains at `e06a_formal_freeze_manifest.json`; the separate correction manifest is required to explain the later analysis-only source hash difference. The current E06 tables and figures are the post-correction outputs.

## 9. Tests and environment validation

Most recently verified project state:

- `agentmemory/tests`: **106/106 passed**.
- `miec` `pip check`: no broken requirements.
- `miec-toolsandbox` `pip check`: no broken requirements.
- ToolSandbox offline tests: **70 passed, 1 deselected**.
- The excluded ToolSandbox module is `tests/tools/rapid_api_search_tools_test.py`.
- The separately deselected test is `tests/roles/execution_environment_test.py::test_invalid_parallel_tool_call`, which imports the RapidAPI `search_stock` tool.

Validation commands:

```bash
conda run -n miec python -m pip check
conda run -n miec python -m unittest discover -s agentmemory/tests -v
conda run -n miec-toolsandbox python -m pip check

cd /mnt/liyang/ToolSandbox
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  conda run -n miec-toolsandbox python -m pytest -q -n 0 tests \
  --ignore=tests/tools/rapid_api_search_tools_test.py \
  --deselect=tests/roles/execution_environment_test.py::test_invalid_parallel_tool_call
```

`-n 0` is intentional: the repository pytest configuration otherwise enables xdist auto-parallelism, which can exceed the server thread limit.

## 10. Manifests and hashes

Shared provenance implementation:

- `evaluation/provenance.py`
- `scripts/run_e02a.py` also supplies checkpoint hashing and common JSON/JSONL helpers reused by later stages.

Canonical locations:

| Scope | Manifest / hash files |
|---|---|
| E00 | `results/e00/aggregate/e00a_run_manifest.json`; E00-B/C debug/full manifests; `e00_final_manifest.json` |
| E01 | `results/e01/aggregate/e01_debug_manifest.json`; `e01_full_manifest.json` |
| E02-A | `results/e02a/debug/e02a_debug_manifest.json`; `results/e02a/aggregate/e02a_manifest.json` |
| E02-B | `results/e02b/model_preflight.json`; per-model manifests; `results/e02b/aggregate/e02b_manifest.json` |
| E03-A | `results/e03a/aggregate/e03a_manifest.json` |
| E03-B | selection manifest, Qwen/Llama run manifests, and `results/e03b/aggregate/e03b_manifest.json` |
| E03-C | pool manifest; Qwen/Llama screening manifests; `e03c_selection_manifest.json` |
| E03-D | `results/e03d/toolsandbox/environment_report.json`; per-model recoverability and memory reports contain input/checkpoint hashes |
| E04-A | selection, memory, formal-freeze, per-model and aggregate manifests under `results/e04a/aggregate/` |
| E05-A | contract report, formal-freeze, per-model and aggregate manifests under `results/e05a/aggregate/` |
| E06-A | `e06a_formal_freeze_manifest.json`; per-model manifests; `e06a_manifest.json`; `e06a_analysis_correction_manifest.json` |
| E07 | `e07_selection_manifest.json`; `e07_memory_manifest.json`; `e07_formal_freeze_manifest.json`; per-model manifests; `e07_manifest.json` |

Manifest conventions:

- Per-run manifests bind config, implementation, raw outputs and checkpoint metadata.
- Aggregate manifests bind raw/model reports to regenerated CSV/report/figure hashes.
- Formal freeze manifests bind configs, scenarios, memories, implementation files and checkpoint digests before formal model execution.
- Selection and memory manifests bind the pre-model frozen set and native-memory generation records.
- E07's formal freeze additionally hashes the retained E04–E06 baseline files.

For final output verification, use the `output_sha256` entries in the aggregate manifest for that stage. For frozen-input verification, use `frozen_file_sha256` and `checkpoint_sha256` in the corresponding formal freeze manifest. Do not infer a file's canonical status solely from its filename; use its referenced manifest/report.

## 11. Canonical current entry points

- Engineering/environment state: `docs/MIEC_ENVIRONMENT.md`
- Project entry: `README.md`
- Current complete project document: `MIEC_MASTER_v1.7_0815.md`
- Stage execution/result documents: `docs/MIEC_E00_...` through `docs/MIEC_E07_...`
- This codebase handoff: `docs/MIEC_CODEBASE_HANDOFF_2026-08-16.md`

Paper-level decisions are intentionally outside this engineering handoff.
