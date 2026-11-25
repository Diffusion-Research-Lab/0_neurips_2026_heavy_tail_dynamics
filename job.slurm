#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --gres=gpu:1

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
PROJECT_ID=0_neurips_2026_heavy_tail_dynamics
VENV="${VENV:-${SCRATCH}/${PROJECT_ID}_runtime/venv}"

module purge || true
conda deactivate 2>/dev/null || true
module load "${JZ_MODULE:-pytorch-gpu/py3/2.8.0}"
cd "${PROJECT_ROOT}"
export ASSET_DIR="${ASSET_DIR:-${WORK}/${PROJECT_ID}_assets}"
export JEANZAY_DATA="${JEANZAY_DATA:-${WORK}/jz_datasets}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${OMP_NUM_THREADS}"

srun --kill-on-bad-exit=1 "${VENV}/bin/python" -u "$@"
