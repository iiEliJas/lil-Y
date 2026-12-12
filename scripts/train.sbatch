#!/bin/bash
#SBATCH --job-name=llm-student
#SBATCH --account=idea_stud
#SBATCH --partition=gpu
#SBATCH --nodelist=IT010146
#SBATCH --gres=gpu:rtx2080ti:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Submit from the repository root. Use the course account on the general GPU queue.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
# uv lives outside $HOME; jobs submitted from a non-interactive shell do not
# inherit it, and the trainer calls `uv pip freeze` to record the environment.
export PATH="/cl_tmp/$USER/llm-course/bin:$PATH"
command -v uv >/dev/null || { echo "uv not found in PATH" >&2; exit 1; }
DATA_DIR="${1:?Usage: sbatch [allocation options] scripts/train.sbatch DATA_DIR RUN_DIR [trainer options]}"
RUN_DIR="${2:?Provide a new output directory}"
shift 2
nvidia-smi
.venv/bin/python pysrc/train.py --data "$DATA_DIR" --out "$RUN_DIR" \
    --config configs/final.json --device cuda --precision float32 \
    --threads "$SLURM_CPUS_PER_TASK" "$@"
