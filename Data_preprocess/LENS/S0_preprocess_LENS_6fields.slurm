#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=prep_LENS
#SBATCH --array=0-2%3
#SBATCH --output=./Data_preprocess/LENS/logs/prep_LENS_%A_%a.out
#SBATCH --error=./Data_preprocess/LENS/logs/prep_LENS_%A_%a.err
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
START_YEAR=402
END_YEAR=2200

CASES=(coupled_TS coupled_SST fixed_TS)
CASE=${CASES[${SLURM_ARRAY_TASK_ID}]}
RUN=${CASE%%_*}
VAR=${CASE#*_}

if [[ ${RUN} == coupled ]]; then
    INPUT_DIR=/depot/wanglei/data/LENS/${VAR}
    if [[ ${VAR} == SST ]]; then
        FILE_PATTERN='b.e11.B1850C5CN.f09_g16.005.pop.h.nday1.SST.*.nc'
    else
        FILE_PATTERN="b.e11.B1850C5CN.f09_g16.005.cam.h1.${VAR}.*.nc"
    fi
else
    INPUT_DIR=/depot/wanglei/data/LENS/FixSST_Outputs
    FILE_PATTERN="f.e11.F1850C5CN.f09_f09.001.cam.h1.${VAR}.*.nc"
fi

OUTPUT_FILE=${OUTPUT_DIR}/LENS_${VAR}_${RUN}_0402_2200_lon130E_70W_lat20N_70N_daily_1dg.nc
WORK_DIR=${OUTPUT_DIR}/.tmp_LENS_${CASE}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}

mkdir -p "${OUTPUT_DIR}" "${WORK_DIR}"
export CDO_TMPDIR=${WORK_DIR}

if [[ -e ${OUTPUT_FILE} ]]; then
    echo "ERROR: output already exists; refusing to overwrite: ${OUTPUT_FILE}" >&2
    exit 1
fi

shopt -s nullglob
INPUT_FILES=("${INPUT_DIR}"/${FILE_PATTERN})
shopt -u nullglob

if [[ ${#INPUT_FILES[@]} -eq 0 ]]; then
    echo "ERROR: no input files found: ${INPUT_DIR}/${FILE_PATTERN}" >&2
    exit 1
fi

echo "Case: ${CASE}"
echo "Input files found: ${#INPUT_FILES[@]}"
echo "Output: ${OUTPUT_FILE}"
echo "Started: $(date)"

TEMP_FILES=()
COUNT=0

for INPUT_FILE in "${INPUT_FILES[@]}"; do
    BASENAME=$(basename "${INPUT_FILE}")

    if [[ ! ${BASENAME} =~ \.([0-9]{8})-([0-9]{8})\.nc$ ]]; then
        echo "ERROR: cannot read date range from ${BASENAME}" >&2
        exit 1
    fi

    FILE_START_YEAR=$((10#${BASH_REMATCH[1]:0:4}))
    FILE_END_YEAR=$((10#${BASH_REMATCH[2]:0:4}))

    if (( FILE_END_YEAR < START_YEAR || FILE_START_YEAR > END_YEAR )); then
        continue
    fi

    COUNT=$((COUNT + 1))
    TEMP_FILE=$(printf '%s/%s_%03d.nc' "${WORK_DIR}" "${CASE}" "${COUNT}")
    TEMP_FILES+=("${TEMP_FILE}")
    echo "Processing ${BASENAME}"

    if [[ ${CASE} == coupled_SST ]]; then
        # POP SST is on a curvilinear grid. Crop with a padded box first,
        # then bilinearly remap to the exact 1-degree target grid.
        cdo -L -P "${SLURM_CPUS_PER_TASK}" -b F32 -f nc4c -z zip_1 \
            -remapbil,"${TARGET_GRID}" \
            -sellonlatbox,125,295,15,75 \
            -selname,"${VAR}" \
            -seldate,0402-01-01,2200-12-31 \
            "${INPUT_FILE}" "${TEMP_FILE}"
    else
        # CAM fields use a regular lat-lon grid. The padded native-grid crop
        # reduces I/O before interpolation to the exact 1-degree target grid.
        cdo -L -P "${SLURM_CPUS_PER_TASK}" -b F32 -f nc4c -z zip_1 \
            -remapbil,"${TARGET_GRID}" \
            -sellonlatbox,125,295,15,75 \
            -selname,"${VAR}" \
            -seldate,0402-01-01,2200-12-31 \
            "${INPUT_FILE}" "${TEMP_FILE}"
    fi
done

if [[ ${#TEMP_FILES[@]} -eq 0 ]]; then
    echo "ERROR: no files overlap 0402-2200" >&2
    exit 1
fi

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
