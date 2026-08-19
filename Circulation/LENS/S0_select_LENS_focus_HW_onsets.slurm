#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=LENS_focus_HW
#SBATCH --array=0-1%2
#SBATCH --output=./Circulation/LENS/logs/LENS_focus_HW_%A_%a.out
#SBATCH --error=./Circulation/LENS/logs/LENS_focus_HW_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00

set -euo pipefail
mkdir -p ./Circulation/LENS/logs
/home/hu1029/.conda/envs/mybase/bin/python \
    ./Circulation/LENS/S0_select_LENS_focus_HW_onsets.py
