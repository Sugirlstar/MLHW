#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=T_Z500_onset
#SBATCH --output=./Circulation/logs/T_Z500_onset_%j.out
#SBATCH --error=./Circulation/logs/T_Z500_onset_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00

set -euo pipefail
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}

/home/hu1029/.conda/envs/mybase/bin/python \
    ./Circulation/S2_composite_surfaceT_Z500_onset.py
