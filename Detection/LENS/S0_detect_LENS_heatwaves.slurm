#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=detect_LENS_HW
#SBATCH --array=0-2%3
#SBATCH --output=./Detection/LENS/logs/detect_LENS_HW_%A_%a.out
#SBATCH --error=./Detection/LENS/logs/detect_LENS_HW_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=05:00:00

set -euo pipefail
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
mkdir -p ./Detection/LENS/logs
/home/hu1029/.conda/envs/mybase/bin/python \
    ./Detection/LENS/S0_detect_LENS_heatwaves.py
