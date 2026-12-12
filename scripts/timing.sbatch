#!/bin/bash
#SBATCH --job-name=llm-timing
#SBATCH --partition=gpu
#SBATCH --account=idea_stud
#SBATCH --nodelist=IT010146
#SBATCH --gres=gpu:rtx2080ti:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONPATH="$PWD/pysrc"

hostname
nvidia-smi
.venv/bin/python scripts/timing.py
