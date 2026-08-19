#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=download_fixTREFHT
#SBATCH --output=./Data_preprocess/LENS/logs/download_fixTREFHT_%j.out
#SBATCH --error=./Data_preprocess/LENS/logs/download_fixTREFHT_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=03:00:00

set -euo pipefail

mkdir -p ./Data_preprocess/LENS/logs
/home/hu1029/.conda/envs/mybase/bin/python \
    ./Data_preprocess/LENS/S3_download_LENS_fixed_TREFHT.py
