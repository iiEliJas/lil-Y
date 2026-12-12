# Course reference documents

These are the original course documents, copied unchanged from
`fundamentals-of-llms-course/practicals/`:

- `assignment.md` — assignment statement and required commands
- `setup.md` — laptop and GSC1 cluster setup
- `submission.md` — Hugging Face packaging and upload

Their commands use the original course layout (`practicals/assignment1/code/...`).
This repository uses a flat layout instead:

| Course path | Path here |
|---|---|
| `practicals/assignment1/code/model.py`, `train.py`, `components.py` | `pysrc/` |
| `practicals/assignment1/code/helpers/` | `pysrc/helpers/` |
| `practicals/assignment1/code/tools.py` | `pysrc/cli.py` |
| `practicals/assignment1/configs/` | `configs/` |
| `practicals/assignment1/tests/` | `tests/` |
| `practicals/assignment1/train.sbatch`, `prepare.sbatch` | `scripts/` |
| `practicals/gpu-check.sbatch` | `scripts/gpu-check.sbatch` |

Run every command from the repository root. `AGENTS.md` and `SPEC.md` use this layout.
