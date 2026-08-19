#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=T2m_global_day
#SBATCH --output=./Data_preprocess/logs/T2m_global_daily_%j.out
#SBATCH --error=./Data_preprocess/logs/T2m_global_daily_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00

set -euo pipefail

module load gcc/11.1.0
module load openmpi/4.1.6
module load cdo

INPUT_FILE=/scratch/bell/hu1029/Data/processed/ERA5_t2m_global_6hourly_1979-2024_1dg.nc
OUTPUT_DIR=./Data_preprocess/Outputs
OUTPUT_FILE=${OUTPUT_DIR}/ERA5_T2m_daily_1deg_lon130E_70W_lat20N_70N_1979_2024.nc

mkdir -p "${OUTPUT_DIR}"
export CDO_TMPDIR=${SLURM_TMPDIR:-/tmp}

if [[ ! -f ${INPUT_FILE} ]]; then
    echo "ERROR: missing input: ${INPUT_FILE}" >&2
    exit 1
fi

if [[ -e ${OUTPUT_FILE} ]]; then
    echo "ERROR: output already exists; refusing to overwrite: ${OUTPUT_FILE}" >&2
    exit 1
fi

echo "Started: $(date)"
echo "Input: ${INPUT_FILE}"
echo "Output: ${OUTPUT_FILE}"

# CDO evaluates the chain from right to left:
#   1. crop the native 1-degree field to 130-290E and 20-70N;
#   2. average the four 6-hourly records in each calendar day.
cdo -L -P "${SLURM_CPUS_PER_TASK}" -b F32 -f nc4c -z zip_4 \
    -daymean \
    -sellonlatbox,130,290,20,70 \
    -selname,t2m \
    "${INPUT_FILE}" "${OUTPUT_FILE}"

echo "Validating output"
cdo -s ntime "${OUTPUT_FILE}"
cdo -s showtimestamp "${OUTPUT_FILE}" | awk '{print "first timestamp:", $1; print "last timestamp:", $NF}'
cdo -s griddes "${OUTPUT_FILE}"
cdo -s sinfo "${OUTPUT_FILE}"

echo "Finished: $(date)"

