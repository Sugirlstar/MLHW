#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=MCA_lag0_bootstrap
#SBATCH --output=./MCA/logs/MCA_lag0_bootstrap_%j.out
#SBATCH --error=./MCA/logs/MCA_lag0_bootstrap_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00

set -euo pipefail

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}

PYTHON=/home/hu1029/.conda/envs/mybase/bin/python
SCRIPT=./MCA/S2_lag0_robust.py

echo "Started at $(date)"
"${PYTHON}" "${SCRIPT}"
echo "Finished at $(date)"
