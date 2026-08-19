#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=rerun_JJA_HW
#SBATCH --output=./Detection/logs/rerun_JJA_HW_%j.out
#SBATCH --error=./Detection/logs/rerun_JJA_HW_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00

set -euo pipefail

PYTHON=/home/hu1029/.conda/envs/mybase/bin/python
CODE_DIR=./Detection
DATA_DIR=./Detection/Outputs

echo "Detection stage started: $(date)"

"${PYTHON}" "${CODE_DIR}/S0_detect_ts_heatwaves.py"
"${PYTHON}" "${CODE_DIR}/S1_plot_climatological_hw_frequency.py"

rm -f \
    "${DATA_DIR}/OISST_SSTanomaly_daily_1982_2021_lon130E_70W_lat20N_70N_1dg.nc" \
    "${DATA_DIR}/ERA5_T2manomaly_daily_1982_2021_lon130E_70W_lat20N_70N_1dg.nc"

SLURM_ARRAY_TASK_ID=0 "${PYTHON}" "${CODE_DIR}/S2_calculate_full_domain_temperature_anomaly.py"
SLURM_ARRAY_TASK_ID=1 "${PYTHON}" "${CODE_DIR}/S2_calculate_full_domain_temperature_anomaly.py"

echo "Detection stage finished: $(date)"
