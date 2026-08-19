#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=rerun_JJA_MCA
#SBATCH --output=./MCA/logs/rerun_JJA_MCA_%j.out
#SBATCH --error=./MCA/logs/rerun_JJA_MCA_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00

set -euo pipefail

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}

PYTHON=/home/hu1029/.conda/envs/mybase/bin/python
CODE_DIR=./MCA

echo "MCA stage started: $(date)"

"${PYTHON}" "${CODE_DIR}/S0_MCA_lagged_NP_CONUS.py"
"${PYTHON}" "${CODE_DIR}/S1_plot_MCA_lagged_NP_CONUS.py"
"${PYTHON}" "${CODE_DIR}/S2_lag0_robust.py"
"${PYTHON}" "${CODE_DIR}/S3_define_HW_focus_regions.py"

echo "MCA stage finished: $(date)"

