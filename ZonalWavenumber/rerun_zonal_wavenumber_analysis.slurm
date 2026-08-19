#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=zonal_wave
#SBATCH --output=./ZonalWavenumber/logs/zonal_wave_%j.out
#SBATCH --error=./ZonalWavenumber/logs/zonal_wave_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00

set -euo pipefail

PYTHON=/home/hu1029/.conda/envs/mybase/bin/python
CODE_DIR=./ZonalWavenumber
mkdir -p "${CODE_DIR}/logs" "${CODE_DIR}/Figures"

echo "Zonal-wavenumber stage started: $(date)"
ZW_REFERENCE_REGION=CONUS \
    "${PYTHON}" "${CODE_DIR}/S0_analyze_LENS_Z500_zonal_spectrum.py"
ZW_REFERENCE_REGION=CONUS \
    "${PYTHON}" "${CODE_DIR}/S1_analyze_ERA5_Z500_zonal_spectrum.py"
ZW_REFERENCE_REGION="North Pacific" \
    "${PYTHON}" "${CODE_DIR}/S0_analyze_LENS_Z500_zonal_spectrum.py"
ZW_REFERENCE_REGION="North Pacific" \
    "${PYTHON}" "${CODE_DIR}/S1_analyze_ERA5_Z500_zonal_spectrum.py"
echo "Zonal-wavenumber stage finished: $(date)"
