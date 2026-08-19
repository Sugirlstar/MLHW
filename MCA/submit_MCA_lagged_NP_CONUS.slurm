#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=MCA_NP_CONUS
#SBATCH --output=./MCA/logs/MCA_NP_CONUS_%j.out
#SBATCH --error=./MCA/logs/MCA_NP_CONUS_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00

set -euo pipefail

PYTHON=/home/hu1029/.conda/envs/mybase/bin/python
SCRIPT=./MCA/S0_MCA_lagged_NP_CONUS.py

if [[ ! -x "${PYTHON}" ]]; then
    echo "ERROR: Python environment not found: ${PYTHON}" >&2
    exit 1
fi
if [[ ! -f "${SCRIPT}" ]]; then
    echo "ERROR: MCA script not found: ${SCRIPT}" >&2
    exit 1
fi

echo "Started at $(date)"
"${PYTHON}" "${SCRIPT}"
echo "Finished at $(date)"
