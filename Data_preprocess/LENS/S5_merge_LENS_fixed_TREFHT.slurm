#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=merge_fixTREFHT
#SBATCH --output=./Data_preprocess/LENS/logs/merge_fixTREFHT_%j.out
#SBATCH --error=./Data_preprocess/LENS/logs/merge_fixTREFHT_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00

set -euo pipefail

module load gcc/11.1.0
module load openmpi/4.1.6
module load cdo

OUTPUT_DIR=./Data_preprocess/Outputs
SEGMENT_DIR=${OUTPUT_DIR}/LENS_TREFHT_fixed_0402_2200_segments
OUTPUT_FILE=${OUTPUT_DIR}/LENS_TREFHT_fixed_0402_2200_lon130E_70W_lat20N_70N_daily_1dg.nc
TEMP_OUTPUT=${OUTPUT_FILE}.part_${SLURM_JOB_ID}

shopt -s nullglob
SEGMENT_FILES=("${SEGMENT_DIR}"/LENS_TREFHT_fixed_*_lon130E_70W_lat20N_70N_daily_1dg.nc)
shopt -u nullglob

if [[ ${#SEGMENT_FILES[@]} -ne 19 ]]; then
    echo "ERROR: expected 19 processed segments, found ${#SEGMENT_FILES[@]}" >&2
    exit 1
fi

if [[ -e ${OUTPUT_FILE} ]]; then
    echo "ERROR: final output already exists; refusing to overwrite: ${OUTPUT_FILE}" >&2
    exit 1
fi

rm -f "${TEMP_OUTPUT}"
export CDO_TMPDIR=${SEGMENT_DIR}

echo "Merging ${#SEGMENT_FILES[@]} ordered segments"
echo "Output: ${OUTPUT_FILE}"
echo "Started: $(date)"

cdo -L -P "${SLURM_CPUS_PER_TASK}" -b F32 -f nc4c -z zip_4 \
    mergetime "${SEGMENT_FILES[@]}" "${TEMP_OUTPUT}"

echo "Validating output"
cdo -s ntime "${TEMP_OUTPUT}"
cdo -s showdate "${TEMP_OUTPUT}" | awk '{print "first date:", $1; print "last date:", $NF}'
cdo -s griddes "${TEMP_OUTPUT}"
cdo -s sinfo "${TEMP_OUTPUT}"

mv "${TEMP_OUTPUT}" "${OUTPUT_FILE}"
echo "Segment files retained for restart/reuse in: ${SEGMENT_DIR}"
echo "Finished: $(date)"
