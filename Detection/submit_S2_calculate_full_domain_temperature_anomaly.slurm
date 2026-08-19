#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=full_Tanom
#SBATCH --array=0-1%2
#SBATCH --output=./Detection/logs/full_Tanom_%A_%a.out
#SBATCH --error=./Detection/logs/full_Tanom_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00

set -euo pipefail

PYTHON=/home/hu1029/.conda/envs/mybase/bin/python
SCRIPT=./Detection/S2_calculate_full_domain_temperature_anomaly.py

mkdir -p ./Detection/logs

"${PYTHON}" "${SCRIPT}"

