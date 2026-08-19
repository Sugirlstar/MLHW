#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=Z500_HW_composite
#SBATCH --output=./Circulation/logs/Z500_HW_composite_%j.out
#SBATCH --error=./Circulation/logs/Z500_HW_composite_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00

set -euo pipefail

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}

mkdir -p ./Circulation/logs
/home/hu1029/.conda/envs/mybase/bin/python \
    ./Circulation/S1_composite_Z500_focus_HW.py
