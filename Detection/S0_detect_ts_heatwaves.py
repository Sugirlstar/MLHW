#!/usr/bin/env python3
"""Detect JJA OISST MHWs and ERA5-T2m CONUS LHWs during 1982-2021."""

from heatwave_detection_core import run_detection


np_input_file = "./Data_preprocess/Outputs/OISST_SST_mean_1981_2024_lon130E_70W_lat20N_70N_1dg.nc"
conus_input_file = "./Data_preprocess/Outputs/ERA5_T2m_daily_1deg_lon130E_70W_lat20N_70N_1979_2024.nc"
output_dir = "./Detection/Outputs"
np_var_name = "sst"
conus_var_name = "t2m"

months = [6, 7, 8]
season_name = "JJA"
start_year = 1982
end_year = 2021
percentile = 90
min_area_km2 = 560000
max_centroid_shift_deg = 5
min_duration_days = 3

# The two domains meet at 125W (235E) but never overlap.
mhw_lat_min, mhw_lat_max = 20, 65
mhw_lon_min, mhw_lon_max = 130, 235
lhw_lat_min, lhw_lat_max = 24, 50
lhw_lon_min, lhw_lon_max = 235, 290

run_detection(
    np_input_file, conus_input_file, output_dir,
    np_var_name, conus_var_name, months, season_name,
    start_year, end_year, percentile, min_area_km2,
    max_centroid_shift_deg, min_duration_days,
    mhw_lat_min, mhw_lat_max, mhw_lon_min, mhw_lon_max,
    lhw_lat_min, lhw_lat_max, lhw_lon_min, lhw_lon_max,
)
