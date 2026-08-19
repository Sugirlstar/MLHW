#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=prep_LENS_TREFHT
#SBATCH --array=0-0%1
#SBATCH --output=./Data_preprocess/LENS/logs/prep_LENS_TREFHT_%A_%a.out
#SBATCH --error=./Data_preprocess/LENS/logs/prep_LENS_TREFHT_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=20:00:00

set -euo pipefail

module load gcc/11.1.0
module load openmpi/4.1.6
module load cdo

CODE_DIR=./Data_preprocess/LENS
OUTPUT_DIR=./Data_preprocess/Outputs
TARGET_GRID=${CODE_DIR}/grid_lon130E_70W_lat20N_70N_1dg.txt

VARIABLES=(TREFHT)
VAR=${VARIABLES[${SLURM_ARRAY_TASK_ID}]}

INPUT_DIR=/depot/wanglei/data/LENS/${VAR}
FILE_PATTERN="b.e11.B1850C5CN.f09_g16.005.cam.h1.${VAR}.*.nc"
OUTPUT_FILE=${OUTPUT_DIR}/LENS_${VAR}_coupled_0402_2200_lon130E_70W_lat20N_70N_daily_1dg.nc
WORK_DIR=${OUTPUT_DIR}/.tmp_LENS_coupled_${VAR}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}

mkdir -p "${OUTPUT_DIR}" "${WORK_DIR}"
export CDO_TMPDIR=${WORK_DIR}

if [[ -e ${OUTPUT_FILE} ]]; then
    echo "ERROR: output already exists; refusing to overwrite: ${OUTPUT_FILE}" >&2
    exit 1
fi

shopt -s nullglob
INPUT_FILES=("${INPUT_DIR}"/${FILE_PATTERN})
shopt -u nullglob

if [[ ${#INPUT_FILES[@]} -ne 18 ]]; then
    echo "ERROR: expected 18 input files, found ${#INPUT_FILES[@]}" >&2
    exit 1
fi

echo "Variable: ${VAR}"
echo "Input files: ${#INPUT_FILES[@]}"
echo "Output: ${OUTPUT_FILE}"
echo "Started: $(date)"

TEMP_FILES=()
COUNT=0

for INPUT_FILE in "${INPUT_FILES[@]}"; do
    COUNT=$((COUNT + 1))
    TEMP_FILE=$(printf '%s/LENS_%s_coupled_%03d.nc' "${WORK_DIR}" "${VAR}" "${COUNT}")
    TEMP_FILES+=("${TEMP_FILE}")

    echo "Processing $(basename "${INPUT_FILE}")"
    cdo -L -P "${SLURM_CPUS_PER_TASK}" -b F32 -f nc4c -z zip_1 \
        -remapbil,"${TARGET_GRID}" \
        -sellonlatbox,125,295,15,75 \
        -selname,"${VAR}" \
        -seldate,0402-01-01,2200-12-31 \
        "${INPUT_FILE}" "${TEMP_FILE}"
done

echo "Merging ${#TEMP_FILES[@]} processed time segments"
cdo -L -P "${SLURM_CPUS_PER_TASK}" -b F32 -f nc4c -z zip_4 \
    mergetime "${TEMP_FILES[@]}" "${OUTPUT_FILE}"

echo "Validating output"
cdo -s ntime "${OUTPUT_FILE}"
cdo -s showdate "${OUTPUT_FILE}" | awk '{print "first date:", $1; print "last date:", $NF}'
cdo -s griddes "${OUTPUT_FILE}"
cdo -s sinfo "${OUTPUT_FILE}"

rm -f "${TEMP_FILES[@]}"
rmdir "${WORK_DIR}"

echo "Finished: $(date)"
