#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=rerun_JJA_circ
#SBATCH --output=./Circulation/logs/rerun_JJA_circ_%j.out
#SBATCH --error=./Circulation/logs/rerun_JJA_circ_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00

set -euo pipefail

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}

PYTHON=/home/hu1029/.conda/envs/mybase/bin/python
CODE_DIR=./Circulation
DATA_DIR=./Circulation

echo "Circulation stage started: $(date)"

rm -f \
    "${DATA_DIR}/ERA5_Z500_daily_1deg_lon130E_70W_lat20N_70N_1979_2021.nc" \
    "${DATA_DIR}/ERA5_Z500anomaly_subtractseasonal_daily_1deg_lon130E_70W_lat20N_70N_1979_2021.nc"

bash "${CODE_DIR}/S0_dailymean_Z500.slurm"
"${PYTHON}" "${CODE_DIR}/S1_composite_Z500_focus_HW.py"
"${PYTHON}" "${CODE_DIR}/S2_composite_surfaceT_Z500_onset.py"
"${PYTHON}" "${CODE_DIR}/S3_composite_surfaceT_Z500_onset_lag20to15.py"
"${PYTHON}" "${CODE_DIR}/S4_composite_surfaceT_Z500_onset_lag20to15_diverging.py"

echo "Circulation stage finished: $(date)"
