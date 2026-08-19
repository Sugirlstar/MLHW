#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=plot_LENS_HW
#SBATCH --array=0-2%3
#SBATCH --output=./Detection/LENS/logs/plot_LENS_HW_%A_%a.out
#SBATCH --error=./Detection/LENS/logs/plot_LENS_HW_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00

set -euo pipefail
/home/hu1029/.conda/envs/mybase/bin/python \
    ./Detection/LENS/S1_plot_LENS_climatological_hw_frequency.py
