#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=detect_OISST_T2m_HW
#SBATCH --output=./Detection/logs/detect_OISST_T2m_HW_%j.out
#SBATCH --error=./Detection/logs/detect_OISST_T2m_HW_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00

set -euo pipefail

PYTHON=/home/hu1029/.conda/envs/mybase/bin/python
SCRIPT=./Detection/S0_detect_ts_heatwaves.py

if [[ ! -x "${PYTHON}" ]]; then
    echo "ERROR: Python environment not found: ${PYTHON}" >&2
    exit 1
fi
if [[ ! -f "${SCRIPT}" ]]; then
    echo "ERROR: detection script not found: ${SCRIPT}" >&2
    exit 1
fi

echo "Started at $(date)"
"${PYTHON}" "${SCRIPT}"
echo "Finished at $(date)"
