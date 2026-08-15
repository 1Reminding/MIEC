# MIEC Environment

## Purpose

`miec` is the project-owned Conda environment for `agentmemory` and its
ToolMaze integration. Do not install project packages into `spec` or other
shared environments.

## Baseline

- Conda environment: `miec`
- Python: `3.11.15`
- CUDA runtime: supplied by the pinned PyTorch wheel
- Direct Python dependencies: `agentmemory/requirements.txt`
- Fully resolved snapshot: `agentmemory/requirements-lock.txt`

ToolSandbox uses a separate Python 3.9 environment because its official
dependency pins are incompatible with the main Python 3.11 stack:

- Conda environment: `miec-toolsandbox`
- Python: `3.9.25`
- Official checkout: `/mnt/liyang/ToolSandbox` at commit
  `165848b9a78cead7ca7fe7c89c688b58e6501219`
- Fully resolved snapshot: `agentmemory/requirements-toolsandbox-lock.txt`

The direct requirements cover local causal-LM scoring, both native/API
ToolMaze entry points, and Matplotlib rendering for the E06-A paper figures.

## Create or reproduce

Run from `/mnt/liyang/xingqinghua`:

```bash
conda create -n miec python=3.11.15 pip=26.0.1 tzdata=2026a -y
conda run -n miec python -m pip install -r agentmemory/requirements.txt
```

For the isolated ToolSandbox stack, first place the official checkout at the
commit recorded below, then run:

```bash
conda create -n miec-toolsandbox python=3.9.25 pip -y
conda run -n miec-toolsandbox python -m pip install -r agentmemory/requirements-toolsandbox-lock.txt
```

Model checkpoints are external data and are not copied into the environment.
Current experiments load them from their existing absolute paths with
`local_files_only=True`.

## Validation

```bash
conda run -n miec python -m pip check
conda run -n miec python -m unittest discover -s agentmemory/tests -v
```

Before a model experiment, also verify `torch.cuda.is_available()` and load the
target checkpoint tokenizer locally. A full model smoke test should be run
after changes to PyTorch, Transformers, Accelerate, CUDA, or model-loading code.

## Validated baseline (2026-08-13)

- `pip check`: no broken requirements
- PyTorch: `2.9.1+cu128`; CUDA available; 8 devices visible
- `agentmemory/tests`: 89/89 passed
- ToolMaze native matched-evidence replay: 24/24 E03-B streams passed
- Local tokenizer load: Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct passed
- Real Qwen model load and A/B candidate-likelihood scoring: passed on GPU 0

## ToolSandbox baseline (2026-08-13)

- Installed from the official checkout with `pip install '.[dev]'`
- `pip check`: no broken requirements
- Offline local tests: 70 passed, 1 RapidAPI-specific test deselected; the
  RapidAPI test module was not run
- E03-D reset/evidence tests: 10/10 passed
- Current full `agentmemory/tests`: 89/89 passed

## E06-A validated baseline (2026-08-14)

- Added direct dependency: Matplotlib `3.10.5`; resolved lock regenerated
- `miec` and `miec-toolsandbox` `pip check`: no broken requirements
- Current full `agentmemory/tests`: 99/99 passed
- Qwen/Llama E06-A formal records: 2,700 + 2,700; both run manifests passed
- TTL=5 exact E04 Static reproduction: 900/900 paired decisions
- Three paper figures rendered and visually inspected in PNG; matching PDF files generated

## E07 validated baseline (2026-08-15)

- `miec` and `miec-toolsandbox` `pip check`: no broken requirements
- ToolSandbox checkout remained at commit `165848b9a78cead7ca7fe7c89c688b58e6501219`
- Current full `agentmemory/tests`: 106/106 passed
- Qwen/Llama E07 formal records: 3,420 + 3,600; both integrity reports passed
- Formal freeze audit: zero changed files; E04–E06 baselines remained unchanged
- Four E07 paper figures visually inspected in PNG; matching PDF files generated
- No dependency changed for E07; requirements and lock files therefore remain unchanged

## Maintenance rule

Edit `requirements.txt` only when project code adds/removes a direct dependency
or an intentional version change is validated. After every environment change:

1. run the validation commands above;
2. regenerate `requirements-lock.txt` from `miec`, or
   `requirements-toolsandbox-lock.txt` from `miec-toolsandbox`, when that
   environment changed;
3. update this baseline if Python/CUDA behavior changes;
4. record experiment-specific software provenance in that experiment's output.

Do not treat either lock file as a human-maintained dependency list; each
records the complete resolved environment, including transitive packages.
