#!/bin/bash

set -euo pipefail

CODE_DIR=./Data_preprocess/LENS
mkdir -p "${CODE_DIR}/logs"

DOWNLOAD_JOB=$(sbatch --parsable "${CODE_DIR}/S3_download_LENS_fixed_TREFHT.slurm")
PREPROCESS_JOB=$(sbatch --parsable --dependency=afterok:${DOWNLOAD_JOB} \
    "${CODE_DIR}/S4_preprocess_LENS_fixed_TREFHT.slurm")
MERGE_JOB=$(sbatch --parsable --dependency=afterok:${PREPROCESS_JOB} \
    "${CODE_DIR}/S5_merge_LENS_fixed_TREFHT.slurm")

echo "Download job: ${DOWNLOAD_JOB}"
echo "Preprocess array: ${PREPROCESS_JOB} (afterok:${DOWNLOAD_JOB})"
echo "Merge job: ${MERGE_JOB} (afterok:${PREPROCESS_JOB})"
