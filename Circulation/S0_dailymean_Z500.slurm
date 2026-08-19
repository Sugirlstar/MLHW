#!/bin/bash
#SBATCH -A ccrc
#SBATCH --partition=cpu
#SBATCH --job-name=daily_Z500
#SBATCH --output=./Circulation/logs/daily_Z500_%j.out
#SBATCH --error=./Circulation/logs/daily_Z500_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00

set -euo pipefail
module load gcc/11.1.0
module load openmpi/4.1.6
module load cdo/2.4.4

input_z500=./Data_preprocess/Outputs/ERA5_Z500_6hr_1deg_lon130E_70W_lat20N_70N_1979_2021.nc
input_z500_anomaly=./Data_preprocess/Outputs/ERA5_Z500anomaly_subtractseasonal_6hr_1deg_lon130E_70W_lat20N_70N_1979_2021.nc
output_dir=./Circulation
output_z500=${output_dir}/ERA5_Z500_daily_1deg_lon130E_70W_lat20N_70N_1979_2021.nc
output_z500_anomaly=${output_dir}/ERA5_Z500anomaly_subtractseasonal_daily_1deg_lon130E_70W_lat20N_70N_1979_2021.nc

mkdir -p "${output_dir}"
mkdir -p ./Circulation/logs

cdo -L -P "${SLURM_CPUS_PER_TASK}" -b F32 -f nc4c -z zip_4 \
    daymean "${input_z500}" "${output_z500}"

cdo -L -P "${SLURM_CPUS_PER_TASK}" -b F32 -f nc4c -z zip_4 \
    daymean "${input_z500_anomaly}" "${output_z500_anomaly}"

cdo -s ntime "${output_z500}"
cdo -s ntime "${output_z500_anomaly}"
