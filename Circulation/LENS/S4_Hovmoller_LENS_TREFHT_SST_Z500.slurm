#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=LENS_Hovmoller
#SBATCH --array=0-2%3
#SBATCH --output=./Circulation/LENS/logs/LENS_Hovmoller_%A_%a.out
#SBATCH --error=./Circulation/LENS/logs/LENS_Hovmoller_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00

set -euo pipefail
mkdir -p ./Circulation/LENS/logs
/home/hu1029/.conda/envs/mybase/bin/python \
    ./Circulation/LENS/S4_Hovmoller_LENS_TREFHT_SST_Z500.py
