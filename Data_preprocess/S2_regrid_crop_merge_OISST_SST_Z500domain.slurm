#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=OISST_Z500dom
#SBATCH --array=0-1%2
#SBATCH --output=./Data_preprocess/logs/OISST_Z500domain_%A_%a.out
#SBATCH --error=./Data_preprocess/logs/OISST_Z500domain_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00

set -euo pipefail

module load gcc/11.1.0
module load openmpi/4.1.6
module load cdo

INPUT_DIR=/depot/wanglei/data/OISSTv2_SST_daily_091981_092024_025dg
OUTPUT_DIR=./Data_preprocess/Outputs

KINDS=(mean anom)
KIND=${KINDS[${SLURM_ARRAY_TASK_ID}]}

if [[ ${KIND} == mean ]]; then
    INPUT_VARIABLE=sst
    OUTPUT_FILE=${OUTPUT_DIR}/OISST_SST_mean_1981_2024_lon130E_70W_lat20N_70N_1dg.nc
else
    INPUT_VARIABLE=anom
    OUTPUT_FILE=${OUTPUT_DIR}/OISST_SST_anom_1981_2024_lon130E_70W_lat20N_70N_1dg.nc
fi

WORK_DIR=${OUTPUT_DIR}/.tmp_OISST_Z500domain_${KIND}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
mkdir -p "${OUTPUT_DIR}" "${WORK_DIR}"
export CDO_TMPDIR=${WORK_DIR}

if [[ -e ${OUTPUT_FILE} ]]; then
    echo "ERROR: output already exists; refusing to overwrite: ${OUTPUT_FILE}" >&2
    exit 1
fi

TEMP_FILES=()

for YEAR in $(seq 1981 2024); do
    INPUT_FILE=${INPUT_DIR}/sst.day.${KIND}.${YEAR}.nc
    TEMP_FILE=${WORK_DIR}/OISST_SST_${KIND}_${YEAR}.nc
    TEMP_FILES+=("${TEMP_FILE}")

    if [[ ! -f ${INPUT_FILE} ]]; then
        echo "ERROR: missing input: ${INPUT_FILE}" >&2
        exit 1
    fi

    echo "Processing ${KIND} ${YEAR}"
    cdo -L -P "${SLURM_CPUS_PER_TASK}" -b F32 -f nc4c -z zip_1 \
        -sellonlatbox,130,290,20,70 \
        -remapbil,r360x181 \
        -selname,"${INPUT_VARIABLE}" \
        "${INPUT_FILE}" "${TEMP_FILE}"
done

echo "Merging ${#TEMP_FILES[@]} annual files"
cdo -L -P "${SLURM_CPUS_PER_TASK}" -b F32 -f nc4c -z zip_4 \
    mergetime "${TEMP_FILES[@]}" "${OUTPUT_FILE}"

echo "Validating output"
cdo -s ntime "${OUTPUT_FILE}"
cdo -s showdate "${OUTPUT_FILE}" | awk '{print "first date:", $1; print "last date:", $NF}'
cdo -s griddes "${OUTPUT_FILE}"
cdo -s sinfo "${OUTPUT_FILE}"

rm -f "${TEMP_FILES[@]}"
rmdir "${WORK_DIR}"

echo "Saved: ${OUTPUT_FILE}"

