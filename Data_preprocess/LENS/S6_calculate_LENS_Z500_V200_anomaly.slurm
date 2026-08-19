#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=LENS_global_circ
#SBATCH --array=0-3%4
#SBATCH --output=./Data_preprocess/LENS/logs/LENS_global_circ_%A_%a.out
#SBATCH --error=./Data_preprocess/LENS/logs/LENS_global_circ_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=02:30:00

set -euo pipefail
module load gcc/11.1.0
module load openmpi/4.1.6
module load cdo

CODE_DIR=./Data_preprocess/LENS
DATA_DIR=./Data_preprocess/Outputs
OUTPUT_DIR=${DATA_DIR}/LENS/Anomaly
GLOBAL_GRID=${CODE_DIR}/grid_global_lon_lat20N_70N_1dg.txt
START_DATE=0402-01-01
END_DATE=2200-12-31

# One independent Slurm task for every variable/run combination.
CASES=(Z500_coupled V200_coupled Z500_fixed V200_fixed)
CASE=${CASES[${SLURM_ARRAY_TASK_ID}]}
VAR=${CASE%%_*}
RUN=${CASE#*_}
if [[ ${RUN} == coupled ]]; then
    INPUT_DIR=/depot/wanglei/data/LENS/${VAR}
    FILE_PATTERN="b.e11.B1850C5CN.f09_g16.005.cam.h1.${VAR}.*.nc"
else
    INPUT_DIR=/depot/wanglei/data/LENS/FixSST_Outputs
    FILE_PATTERN="f.e11.F1850C5CN.f09_f09.001.cam.h1.${VAR}.*.nc"
fi

# Persistent, restartable products. Legacy files have different names and are
# deliberately left untouched until the new results have been validated.
SEGMENT_ROOT=${DATA_DIR}/LENS/GlobalZonalSegments/${CASE}_0402_2200
GLOBAL_SEGMENT_DIR=${SEGMENT_ROOT}/global_20N_70N_1dg
ZONAL_SEGMENT_DIR=${SEGMENT_ROOT}/subtract_global_zonal_mean
MONTHLY_SEGMENT_DIR=${SEGMENT_ROOT}/monthly_mean
FINAL_SEGMENT_DIR=${SEGMENT_ROOT}/regional_anomaly
WORK_DIR=${SEGMENT_ROOT}/work
GLOBAL_FILE=${DATA_DIR}/LENS_${VAR}_${RUN}_0402_2200_global_lon_lat20N_70N_daily_1dg.nc
MONTHLY_FILE=${WORK_DIR}/${CASE}_monthly_mean.nc
MONTHLY_SMOOTHED=${WORK_DIR}/${CASE}_monthly_running_mean_3.nc
CLIMATOLOGY_FILE=${OUTPUT_DIR}/LENS_${VAR}_${RUN}_global_zonal_anomaly_monthly_climatology_0402_2200_lat20N_70N_1dg.nc
OUTPUT_FILE=${OUTPUT_DIR}/LENS_${VAR}anomaly_${RUN}_subtract_global_zonal_seasonal_0402_2200_lon130E_70W_lat20N_70N_daily_1dg.nc
mkdir -p "${OUTPUT_DIR}" "${GLOBAL_SEGMENT_DIR}" "${ZONAL_SEGMENT_DIR}" \
    "${MONTHLY_SEGMENT_DIR}" "${FINAL_SEGMENT_DIR}" "${WORK_DIR}"
export CDO_TMPDIR=${WORK_DIR}

FILE_WORKERS=${FILE_WORKERS:-4}
CDO_THREADS=${CDO_THREADS:-8}
if (( FILE_WORKERS * CDO_THREADS > SLURM_CPUS_PER_TASK )); then
    echo "ERROR: FILE_WORKERS * CDO_THREADS exceeds SLURM_CPUS_PER_TASK" >&2
    exit 1
fi

valid_nc() {
    [[ -s $1 ]] && cdo -s ntime "$1" >/dev/null 2>&1 && (( $(cdo -s ntime "$1") > 0 ))
}

if valid_nc "${OUTPUT_FILE}"; then
    echo "Final output already exists and is readable; leaving it unchanged: ${OUTPUT_FILE}"
    exit 0
elif [[ -e ${OUTPUT_FILE} ]]; then
    echo "ERROR: final output exists but failed validation: ${OUTPUT_FILE}" >&2
    exit 1
fi

shopt -s nullglob
SOURCE_FILES=("${INPUT_DIR}"/${FILE_PATTERN})
shopt -u nullglob
if [[ ${#SOURCE_FILES[@]} -eq 0 ]]; then
    echo "ERROR: no inputs found: ${INPUT_DIR}/${FILE_PATTERN}" >&2
    exit 1
fi
# Fixed-SST storage also contains centuries outside 0402-2200. Exclude those
# before parallel processing; asking CDO to seldate a non-overlapping file
# would create an invalid empty segment.
INPUT_FILES=()
for INPUT_FILE in "${SOURCE_FILES[@]}"; do
    BASENAME=$(basename "${INPUT_FILE}")
    if [[ ! ${BASENAME} =~ \.([0-9]{8})-([0-9]{8})\.nc$ ]]; then
        echo "ERROR: cannot parse source dates: ${BASENAME}" >&2
        exit 1
    fi
    FILE_START_YEAR=$((10#${BASH_REMATCH[1]:0:4}))
    FILE_END_YEAR=$((10#${BASH_REMATCH[2]:0:4}))
    if (( FILE_END_YEAR >= 402 && FILE_START_YEAR <= 2200 )); then
        INPUT_FILES+=("${INPUT_FILE}")
    fi
done
[[ ${#INPUT_FILES[@]} -gt 0 ]] || { echo "ERROR: no source files overlap 0402-2200" >&2; exit 1; }
MANIFEST=${WORK_DIR}/manifest.tsv
: > "${MANIFEST}"
for INDEX in "${!INPUT_FILES[@]}"; do
    printf '%03d\t%s\n' "$((INDEX + 1))" "${INPUT_FILES[INDEX]}" >> "${MANIFEST}"
done
echo "Case=${CASE}; files=${#INPUT_FILES[@]}; file workers=${FILE_WORKERS}; CDO threads=${CDO_THREADS}"

# Phase 1: crop latitude and remap each source file to global 1 degree in parallel.
export VAR START_DATE END_DATE GLOBAL_GRID GLOBAL_SEGMENT_DIR CDO_THREADS SLURM_JOB_ID
process_global_segment() {
    local index=$1 input_file=$2 output_file part_file
    output_file=$(printf '%s/%s_global_%s.nc' "${GLOBAL_SEGMENT_DIR}" "${VAR}" "${index}")
    if valid_nc "${output_file}"; then echo "[global skip] ${output_file}"; return; fi
    part_file=${output_file}.part_${SLURM_JOB_ID}; rm -f "${part_file}"
    cdo -L -P "${CDO_THREADS}" -b F32 -f nc4c -z zip_1 \
        -remapbil,"${GLOBAL_GRID}" -sellonlatbox,0,360,15,75 \
        -selname,"${VAR}" -seldate,"${START_DATE}","${END_DATE}" \
        "${input_file}" "${part_file}"
    valid_nc "${part_file}"; mv "${part_file}" "${output_file}"
}
export -f valid_nc process_global_segment
xargs -P "${FILE_WORKERS}" -n 2 bash -c 'process_global_segment "$1" "$2"' _ < "${MANIFEST}"

mapfile -t GLOBAL_SEGMENTS < <(find "${GLOBAL_SEGMENT_DIR}" -maxdepth 1 -type f -name '*.nc' | sort)
[[ ${#GLOBAL_SEGMENTS[@]} -eq ${#INPUT_FILES[@]} ]] || { echo "ERROR: incomplete global segments" >&2; exit 1; }
if ! valid_nc "${GLOBAL_FILE}"; then
    PART=${GLOBAL_FILE}.part_${SLURM_JOB_ID}; rm -f "${PART}"
    cdo -L -P "${SLURM_CPUS_PER_TASK}" -b F32 -f nc4c -z zip_4 mergetime "${GLOBAL_SEGMENTS[@]}" "${PART}"
    valid_nc "${PART}"; mv "${PART}" "${GLOBAL_FILE}"
fi

# Phase 2: global zonal anomaly and monthly means, parallel over time segments.
# Source segments end at year boundaries, so no month is split between files.
export ZONAL_SEGMENT_DIR MONTHLY_SEGMENT_DIR
process_zonal_segment() {
    local index=$1 global_file zonal_file monthly_file part
    global_file=$(printf '%s/%s_global_%s.nc' "${GLOBAL_SEGMENT_DIR}" "${VAR}" "${index}")
    zonal_file=$(printf '%s/%s_zonal_%s.nc' "${ZONAL_SEGMENT_DIR}" "${VAR}" "${index}")
    monthly_file=$(printf '%s/%s_monthly_%s.nc' "${MONTHLY_SEGMENT_DIR}" "${VAR}" "${index}")
    if ! valid_nc "${zonal_file}"; then
        part=${zonal_file}.part_${SLURM_JOB_ID}; rm -f "${part}"
        cdo -L -P "${CDO_THREADS}" -b F32 -f nc4c -z zip_1 \
            sub -selname,"${VAR}" "${global_file}" \
            -enlarge,"${global_file}" -zonmean -selname,"${VAR}" "${global_file}" "${part}"
        valid_nc "${part}"; mv "${part}" "${zonal_file}"
    fi
    if ! valid_nc "${monthly_file}"; then
        part=${monthly_file}.part_${SLURM_JOB_ID}; rm -f "${part}"
        cdo -L -P "${CDO_THREADS}" -b F32 -f nc4c -z zip_2 monmean "${zonal_file}" "${part}"
        valid_nc "${part}"; mv "${part}" "${monthly_file}"
    fi
}
export -f process_zonal_segment
cut -f1 "${MANIFEST}" | xargs -P "${FILE_WORKERS}" -n 1 bash -c 'process_zonal_segment "$1"' _

mapfile -t MONTHLY_SEGMENTS < <(find "${MONTHLY_SEGMENT_DIR}" -maxdepth 1 -type f -name '*.nc' | sort)
[[ ${#MONTHLY_SEGMENTS[@]} -eq ${#INPUT_FILES[@]} ]] || { echo "ERROR: incomplete monthly segments" >&2; exit 1; }
rm -f "${MONTHLY_FILE}.part" "${MONTHLY_SMOOTHED}.part" "${CLIMATOLOGY_FILE}.part"
cdo -L -P "${SLURM_CPUS_PER_TASK}" -b F32 -f nc4c -z zip_2 mergetime "${MONTHLY_SEGMENTS[@]}" "${MONTHLY_FILE}.part"
mv "${MONTHLY_FILE}.part" "${MONTHLY_FILE}"
cdo -L -P "${SLURM_CPUS_PER_TASK}" -b F32 -f nc4c -z zip_2 runmean,3 "${MONTHLY_FILE}" "${MONTHLY_SMOOTHED}.part"
mv "${MONTHLY_SMOOTHED}.part" "${MONTHLY_SMOOTHED}"
cdo -L -P "${SLURM_CPUS_PER_TASK}" -b F32 -f nc4c -z zip_2 ymonmean "${MONTHLY_SMOOTHED}" "${CLIMATOLOGY_FILE}.part"
mv "${CLIMATOLOGY_FILE}.part" "${CLIMATOLOGY_FILE}"

# Phase 3: subtract the common climatology and only then crop the study domain.
export FINAL_SEGMENT_DIR CLIMATOLOGY_FILE
process_final_segment() {
    local index=$1 zonal_file output_file part
    zonal_file=$(printf '%s/%s_zonal_%s.nc' "${ZONAL_SEGMENT_DIR}" "${VAR}" "${index}")
    output_file=$(printf '%s/%s_anomaly_%s.nc' "${FINAL_SEGMENT_DIR}" "${VAR}" "${index}")
    if valid_nc "${output_file}"; then echo "[anomaly skip] ${output_file}"; return; fi
    part=${output_file}.part_${SLURM_JOB_ID}; rm -f "${part}"
    cdo -L -P "${CDO_THREADS}" -b F32 -f nc4c -z zip_2 \
        -sellonlatbox,130,290,20,70 -ymonsub "${zonal_file}" "${CLIMATOLOGY_FILE}" "${part}"
    valid_nc "${part}"; mv "${part}" "${output_file}"
}
export -f process_final_segment
cut -f1 "${MANIFEST}" | xargs -P "${FILE_WORKERS}" -n 1 bash -c 'process_final_segment "$1"' _

mapfile -t FINAL_SEGMENTS < <(find "${FINAL_SEGMENT_DIR}" -maxdepth 1 -type f -name '*.nc' | sort)
[[ ${#FINAL_SEGMENTS[@]} -eq ${#INPUT_FILES[@]} ]] || { echo "ERROR: incomplete final segments" >&2; exit 1; }
PART=${OUTPUT_FILE}.part_${SLURM_JOB_ID}; rm -f "${PART}"
cdo -L -P "${SLURM_CPUS_PER_TASK}" -b F32 -f nc4c -z zip_4 mergetime "${FINAL_SEGMENTS[@]}" "${PART}"
valid_nc "${PART}"; mv "${PART}" "${OUTPUT_FILE}"

echo "Validating final products"
GLOBAL_NTIME=$(cdo -s ntime "${GLOBAL_FILE}")
FINAL_NTIME=$(cdo -s ntime "${OUTPUT_FILE}")
CLIM_NTIME=$(cdo -s ntime "${CLIMATOLOGY_FILE}")
[[ ${GLOBAL_NTIME} -eq ${FINAL_NTIME} ]] || { echo "ERROR: global/final timestep mismatch" >&2; exit 1; }
[[ ${CLIM_NTIME} -eq 12 ]] || { echo "ERROR: climatology does not contain 12 months" >&2; exit 1; }
GLOBAL_XSIZE=$(cdo -s griddes "${GLOBAL_FILE}" | awk '$1 == "xsize" {print $3; exit}')
FINAL_XSIZE=$(cdo -s griddes "${OUTPUT_FILE}" | awk '$1 == "xsize" {print $3; exit}')
[[ ${GLOBAL_XSIZE} -eq 360 ]] || { echo "ERROR: global output xsize=${GLOBAL_XSIZE}, expected 360" >&2; exit 1; }
[[ ${FINAL_XSIZE} -eq 161 ]] || { echo "ERROR: regional output xsize=${FINAL_XSIZE}, expected 161" >&2; exit 1; }
echo "Timesteps: ${FINAL_NTIME}; global xsize: ${GLOBAL_XSIZE}; regional xsize: ${FINAL_XSIZE}"
cdo -s showdate "${OUTPUT_FILE}" | awk '{print "first date:", $1; print "last date:", $NF}'
cdo -s griddes "${OUTPUT_FILE}"
cdo -s sinfo "${OUTPUT_FILE}"
echo "Old regional/anomaly files were retained unchanged."
echo "Finished ${CASE}: $(date)"
