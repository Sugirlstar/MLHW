#!/usr/bin/env python3

import os
from lens_detection_core import detect_one_field


# Parameters
task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
output_dir = "./Detection/LENS/Outputs"
start_year = 402
end_year = 2200
months = [6, 7, 8]
season_name = "JJA"
percentile = 90
min_area_km2 = 560000
max_centroid_shift_deg = 5
min_duration_days = 3

cases = [
    {
        "input_file": "./Data_preprocess/Outputs/LENS_SST_coupled_0402_2200_lon130E_70W_lat20N_70N_daily_1dg.nc",
        "variable": "SST", "event_type": "MHW_NorthPacific",
        "source_name": "LENS_SST_coupled", "lat_min": 20, "lat_max": 65,
        "lon_min": 130, "lon_max": 234, "ocean_only": True,
    },
    {
        "input_file": "./Data_preprocess/Outputs/LENS_TREFHT_coupled_0402_2200_lon130E_70W_lat20N_70N_daily_1dg.nc",
        "variable": "TREFHT", "event_type": "LHW_CONUS",
        "source_name": "LENS_TREFHT_coupled", "lat_min": 24, "lat_max": 50,
        "lon_min": 235, "lon_max": 290, "ocean_only": False,
    },
    {
        "input_file": "./Data_preprocess/Outputs/LENS_TREFHT_fixed_0402_2200_lon130E_70W_lat20N_70N_daily_1dg.nc",
        "variable": "TREFHT", "event_type": "LHW_CONUS",
        "source_name": "LENS_TREFHT_fixed", "lat_min": 24, "lat_max": 50,
        "lon_min": 235, "lon_max": 290, "ocean_only": False,
    },
]

case = cases[task_id]
detect_one_field(
    case["input_file"], case["variable"], output_dir,
    case["event_type"], case["source_name"],
    case["lat_min"], case["lat_max"], case["lon_min"], case["lon_max"],
    case["ocean_only"], start_year, end_year, months, season_name,
    percentile, min_area_km2, max_centroid_shift_deg, min_duration_days,
)
