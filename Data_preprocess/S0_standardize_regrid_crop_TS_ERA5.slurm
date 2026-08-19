#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=prep_TS_ERA5
#SBATCH --output=./Data_preprocess/logs/prep_TS_ERA5_%j.out
#SBATCH --error=./Data_preprocess/logs/prep_TS_ERA5_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00

set -euo pipefail

module load gcc/11.1.0  
module load openmpi/4.1.6
module load cdo

INPUT_FILE=/depot/wanglei/data/TS_ERA5.nc
OUTPUT_DIR=./Data_preprocess/Outputs
OUTPUT_FILE=${OUTPUT_DIR}/TS_ERA5_daily_1deg_lon130E_70W_lat20N_70N_1979_2021.nc
INPUT_GRID=./Data_preprocess/grid_TS_ERA5_025deg_NH.txt

if [[ ! -f "${INPUT_FILE}" ]]; then
    echo "ERROR: input file does not exist: ${INPUT_FILE}" >&2
    exit 1
fi

if [[ ! -f "${INPUT_GRID}" ]]; then
    echo "ERROR: CDO input-grid description does not exist: ${INPUT_GRID}" >&2
    exit 1
fi

if [[ -e "${OUTPUT_FILE}" ]]; then
    echo "ERROR: output already exists; refusing to overwrite: ${OUTPUT_FILE}" >&2
    exit 1
fi

mkdir -p "${OUTPUT_DIR}"

# The source contains exactly 26,298 daily records covering 1950-01-01
# through 2021-12-31, but its float32 YYYYMMDD-like time coordinate is not
# CF-compliant. CDO evaluates chained operators from right to left:
#
#   1. settaxis: rebuild the time axis as consecutive daily timestamps.
#   2. setcalendar: attach a standard Gregorian calendar.
#   3. seldate: retain 1979-01-01 through 2021-12-31.
#   4. setgrid: identify the metadata-deficient input as a regular 0.25-degree
#      lon-lat grid (1440 x 361, 0-90N).
#   5. remapbil: bilinearly interpolate to a global regular 1-degree grid.
#   6. sellonlatbox: retain 130E-70W (130-290E) and 20-70N from the
#      1-degree grid, producing a compact 161 x 51 regional grid.
#
# -L enables low-memory streaming, -P uses the allocated OpenMP threads,
# and nc4c/zip_4 produces compressed NetCDF4-classic output.
export CDO_TMPDIR=${SLURM_TMPDIR:-/tmp}

echo "Starting CDO processing at $(date)"
echo "Input:  ${INPUT_FILE}"
echo "Output: ${OUTPUT_FILE}"

cdo -L -P "${SLURM_CPUS_PER_TASK}" -b F32 -f nc4c -z zip_4 \
    -sellonlatbox,130,290,20,70 \
    -remapbil,r360x181 \
    -setgrid,"${INPUT_GRID}" \
    -seldate,1979-01-01,2021-12-31 \
    -setcalendar,standard \
    -settaxis,1950-01-01,00:00:00,1day \
    "${INPUT_FILE}" "${OUTPUT_FILE}"

echo "Finished CDO processing at $(date)"
echo
echo "Output verification:"
cdo -s ntime "${OUTPUT_FILE}"
cdo -s showdate "${OUTPUT_FILE}" | awk '{print "first date:", $1; print "last date:", $NF}'
cdo -s griddes "${OUTPUT_FILE}"
cdo -s sinfo "${OUTPUT_FILE}"
