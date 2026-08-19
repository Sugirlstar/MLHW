#!/bin/bash

set -euo pipefail

CODE_DIR=./Data_preprocess/LENS
mkdir -p "${CODE_DIR}/logs"

SURFACE_JOB=$(sbatch --parsable "${CODE_DIR}/S0_preprocess_LENS_6fields.slurm")
CIRCULATION_JOB=$(sbatch --parsable "${CODE_DIR}/S6_calculate_LENS_Z500_V200_anomaly.slurm")

echo "TS/SST preprocessing array: ${SURFACE_JOB}"
echo "Z500/V200 global-zonal anomaly array: ${CIRCULATION_JOB}"
