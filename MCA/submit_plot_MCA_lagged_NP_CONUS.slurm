#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=plot_MCA
#SBATCH --output=./MCA/logs/plot_MCA_%j.out
#SBATCH --error=./MCA/logs/plot_MCA_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00

set -euo pipefail

PYTHON=/home/hu1029/.conda/envs/mybase/bin/python
SCRIPT=./MCA/S1_plot_MCA_lagged_NP_CONUS.py

echo "Started at $(date)"
"${PYTHON}" "${SCRIPT}"
echo "Finished at $(date)"
