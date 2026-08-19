#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=crop_Z500_ERA5
#SBATCH --output=./Data_preprocess/logs/crop_Z500_ERA5_%j.out
#SBATCH --error=./Data_preprocess/logs/crop_Z500_ERA5_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00

set -euo pipefail

module load gcc/11.1.0
module load openmpi/4.1.6
module load cdo

INPUT_Z500=/scratch/bell/hu1029/Data/processed/ERA5_Z500_6hr_1979_2021_1dg.nc
INPUT_Z500_ANOM=/scratch/bell/hu1029/Data/processed/ERA5_Z500anomaly_subtractseasonal_6hr_1979_2021_1dg.nc

OUTPUT_DIR=./Data_preprocess/Outputs
OUTPUT_Z500=${OUTPUT_DIR}/ERA5_Z500_6hr_1deg_lon130E_70W_lat20N_70N_1979_2021.nc
OUTPUT_Z500_ANOM=${OUTPUT_DIR}/ERA5_Z500anomaly_subtractseasonal_6hr_1deg_lon130E_70W_lat20N_70N_1979_2021.nc

mkdir -p "${OUTPUT_DIR}"

for INPUT_FILE in "${INPUT_Z500}" "${INPUT_Z500_ANOM}"; do
    if [[ ! -f "${INPUT_FILE}" ]]; then
        echo "ERROR: input file does not exist: ${INPUT_FILE}" >&2
        exit 1
    fi
done

for OUTPUT_FILE in "${OUTPUT_Z500}" "${OUTPUT_Z500_ANOM}"; do
    if [[ -e "${OUTPUT_FILE}" ]]; then
        echo "ERROR: output already exists; refusing to overwrite: ${OUTPUT_FILE}" >&2
        exit 1
    fi
done

export CDO_TMPDIR=${SLURM_TMPDIR:-/tmp}

echo "Starting at $(date)"

cdo -L -P "${SLURM_CPUS_PER_TASK}" -b F32 -f nc4c -z zip_4 \
    -sellonlatbox,130,290,20,70 \
    "${INPUT_Z500}" "${OUTPUT_Z500}"

cdo -L -P "${SLURM_CPUS_PER_TASK}" -b F32 -f nc4c -z zip_4 \
    -sellonlatbox,130,290,20,70 \
    "${INPUT_Z500_ANOM}" "${OUTPUT_Z500_ANOM}"

echo "Finished at $(date)"

for OUTPUT_FILE in "${OUTPUT_Z500}" "${OUTPUT_Z500_ANOM}"; do
    echo
    echo "Output: ${OUTPUT_FILE}"
    cdo -s ntime "${OUTPUT_FILE}"
    cdo -s griddes "${OUTPUT_FILE}"
    cdo -s sinfo "${OUTPUT_FILE}"
done
