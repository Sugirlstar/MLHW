#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=LENS_surface_comp
#SBATCH --array=0-1%2
#SBATCH --output=./Circulation/LENS/logs/LENS_surface_comp_%A_%a.out
#SBATCH --error=./Circulation/LENS/logs/LENS_surface_comp_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00

set -euo pipefail
/home/hu1029/.conda/envs/mybase/bin/python \
    ./Circulation/LENS/S1_composite_LENS_surfaceT_Z500_lag20to15.py
