#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=LENS_Tanom
#SBATCH --array=0-2%3
#SBATCH --output=./Detection/LENS/logs/LENS_Tanom_%A_%a.out
#SBATCH --error=./Detection/LENS/logs/LENS_Tanom_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=05:00:00

set -euo pipefail
module load gcc/11.1.0
module load openmpi/4.1.6
module load cdo

INPUT_DIR=./Data_preprocess/Outputs
OUTPUT_DIR=./Data_preprocess/Outputs/LENS/Anomaly
CASES=(SST_coupled TREFHT_coupled TREFHT_fixed)
CASE=${CASES[${SLURM_ARRAY_TASK_ID}]}
VAR=${CASE%%_*}
RUN=${CASE#*_}
INPUT_FILE=${INPUT_DIR}/LENS_${VAR}_${RUN}_0402_2200_lon130E_70W_lat20N_70N_daily_1dg.nc
CLIMATOLOGY_FILE=${OUTPUT_DIR}/LENS_${VAR}_${RUN}_calendar_day_climatology_0402_2200_lon130E_70W_lat20N_70N_1dg.nc
OUTPUT_FILE=${OUTPUT_DIR}/LENS_${VAR}anomaly_${RUN}_0402_2200_lon130E_70W_lat20N_70N_daily_1dg.nc

mkdir -p "${OUTPUT_DIR}"
if [[ -e ${OUTPUT_FILE} ]]; then
    echo "ERROR: output already exists: ${OUTPUT_FILE}" >&2
    exit 1
fi

echo "Calculating calendar-day climatology: $(date)"
cdo -L -P "${SLURM_CPUS_PER_TASK}" -b F32 -f nc4c -z zip_2 \
    ydaymean "${INPUT_FILE}" "${CLIMATOLOGY_FILE}"
echo "Subtracting calendar-day climatology: $(date)"
cdo -L -P "${SLURM_CPUS_PER_TASK}" -b F32 -f nc4c -z zip_2 \
    ydaysub "${INPUT_FILE}" "${CLIMATOLOGY_FILE}" "${OUTPUT_FILE}"
cdo -s ntime "${OUTPUT_FILE}"
echo "Finished: $(date)"
