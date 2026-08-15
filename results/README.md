# Results layout

This repository keeps compact aggregate reports, CSV tables, manifests, freeze
records, and paper figures under `results/e00/` through `results/e07/`.

Large raw/debug/preflight JSONL logs are intentionally excluded from Git. They
remain on the experiment server and are identified by the input/output hashes
stored in each stage manifest. Formal runs can be regenerated from the
checked-in code/configs/frozen inputs plus the external model and benchmark
paths documented in `docs/MIEC_CODEBASE_HANDOFF_2026-08-16.md`.

Do not treat a file as canonical based only on its filename. Use the stage
aggregate manifest and, where present, its formal-freeze, selection, memory, or
analysis-correction manifest.
