#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=get_LENS_atm
#SBATCH --array=0-1%2
#SBATCH --output=./Data_preprocess/LENS/logs/download_LENS_%A_%a.out
#SBATCH --error=./Data_preprocess/LENS/logs/download_LENS_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=20:00:00

set -euo pipefail

CODE_DIR=./Data_preprocess/LENS
mkdir -p "${CODE_DIR}/logs"

python3 "${CODE_DIR}/S1_download_LENS_TREFHT_V200.py"

