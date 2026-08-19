#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=prep_fixTREFHT
#SBATCH --array=0-18%19
#SBATCH --output=./Data_preprocess/LENS/logs/prep_fixTREFHT_%A_%a.out
#SBATCH --error=./Data_preprocess/LENS/logs/prep_fixTREFHT_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00

set -euo pipefail

module load gcc/11.1.0
module load openmpi/4.1.6
module load cdo

CODE_DIR=./Data_preprocess/LENS
INPUT_DIR=/depot/wanglei/data/LENS/FixSST_Outputs
OUTPUT_DIR=./Data_preprocess/Outputs
SEGMENT_DIR=${OUTPUT_DIR}/LENS_TREFHT_fixed_0402_2200_segments
TARGET_GRID=${CODE_DIR}/grid_lon130E_70W_lat20N_70N_1dg.txt
FILE_PATTERN='f.e11.F1850C5CN.f09_f09.001.cam.h1.TREFHT.*.nc'

mkdir -p "${SEGMENT_DIR}"

shopt -s nullglob
INPUT_FILES=("${INPUT_DIR}"/${FILE_PATTERN})
shopt -u nullglob

if [[ ${#INPUT_FILES[@]} -ne 19 ]]; then
    echo "ERROR: expected 19 fixed-SST TREFHT files, found ${#INPUT_FILES[@]}" >&2
    exit 1
fi

INPUT_FILE=${INPUT_FILES[${SLURM_ARRAY_TASK_ID}]}
BASENAME=$(basename "${INPUT_FILE}" .nc)
DATE_RANGE=${BASENAME##*.TREFHT.}
SEGMENT_FILE=${SEGMENT_DIR}/LENS_TREFHT_fixed_${DATE_RANGE}_lon130E_70W_lat20N_70N_daily_1dg.nc
TEMP_FILE=${SEGMENT_FILE}.part_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}

if [[ -s ${SEGMENT_FILE} ]]; then
    NTIME=$(cdo -s ntime "${SEGMENT_FILE}")
    if (( NTIME > 0 )); then
        echo "SKIP: valid segment already exists (${NTIME} timesteps): ${SEGMENT_FILE}"
        exit 0
    fi
fi

rm -f "${TEMP_FILE}"
export CDO_TMPDIR=${SEGMENT_DIR}

echo "Task: ${SLURM_ARRAY_TASK_ID}"
echo "Input: ${INPUT_FILE}"
echo "Output: ${SEGMENT_FILE}"
echo "Started: $(date)"

cdo -L -P "${SLURM_CPUS_PER_TASK}" -b F32 -f nc4c -z zip_1 \
    -remapbil,"${TARGET_GRID}" \
    -sellonlatbox,125,295,15,75 \
    -selname,TREFHT \
    -seldate,0402-01-01,2200-12-31 \
    "${INPUT_FILE}" "${TEMP_FILE}"

NTIME=$(cdo -s ntime "${TEMP_FILE}")
if (( NTIME <= 0 )); then
    echo "ERROR: processed segment has no timesteps: ${TEMP_FILE}" >&2
    exit 1
fi

mv "${TEMP_FILE}" "${SEGMENT_FILE}"
echo "Timesteps: ${NTIME}"
echo "Finished: $(date)"
