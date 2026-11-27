#!/usr/bin/env bash
# Generic Slurm job. Adjust the #SBATCH lines to your cluster before submitting.
# Usage: sbatch jobs/slurm_train.sh PIPELINE DATASET [MODE] [STAGE] [extra run_experiment.py options]
# Example: sbatch jobs/slurm_train.sh fm reb3d train stage1 --data-root /path/to/reb3d
#SBATCH --job-name=radar-pose
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

PIPELINE="${1:?Usage: sbatch jobs/slurm_train.sh PIPELINE DATASET [MODE] [STAGE]}"
DATASET="${2:?Usage: sbatch jobs/slurm_train.sh PIPELINE DATASET [MODE] [STAGE]}"
MODE="${3:-train}"
STAGE="${4:-}"
EXTRA_ARGS=("${@:5}")

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
mkdir -p logs

# Change this if your cluster uses modules instead of Conda.
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate radar-pose-benchmark

ARGS=(
  scripts/run_experiment.py
  --config configs/main.yaml
  --pipeline "$PIPELINE"
  --dataset "$DATASET"
  --mode "$MODE"
)
if [[ -n "$STAGE" ]]; then
  ARGS+=(--stage "$STAGE")
fi
ARGS+=(${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"})
python "${ARGS[@]}"

