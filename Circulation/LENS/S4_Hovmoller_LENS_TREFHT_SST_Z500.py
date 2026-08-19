#!/usr/bin/env python3

import os
import time
import warnings
import numpy as np
import pandas as pd
import xarray as xr


# Parameters
task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
cases = [
    ("coupled", "CONUS"),
    ("fixed", "CONUS"),
    ("coupled", "North Pacific"),
]
if task_id < 0 or task_id >= len(cases):
    raise ValueError("SLURM_ARRAY_TASK_ID must be 0, 1, or 2")
run, reference_region = cases[task_id]
sample_type = "onset_only"
reference_kind = "LHW" if reference_region == "CONUS" else "MHW"
reference_tag = (
    "focusHW20pct" if reference_region == "CONUS" else "NP_focusMHW20pct"
)
sample_tag = reference_tag + "_" + sample_type
sample_file = "./Circulation/LENS/Outputs/" + run + "/LENS_" + run + "_focusHW_sample_dates.csv"
anomaly_dir = "./Data_preprocess/Outputs/LENS/Anomaly"
trefht_file = anomaly_dir + "/LENS_TREFHTanomaly_" + run + "_0402_2200_lon130E_70W_lat20N_70N_daily_1dg.nc"
z500_file = anomaly_dir + "/LENS_Z500anomaly_" + run + "_subtract_global_zonal_seasonal_0402_2200_lon130E_70W_lat20N_70N_daily_1dg.nc"
sst_file = anomaly_dir + "/LENS_SSTanomaly_coupled_0402_2200_lon130E_70W_lat20N_70N_daily_1dg.nc"
output_dir = "./Circulation/LENS/Outputs/Hovmoller"
latitude_variants = [
    ("40N", 40, 40),
    ("35N_45Nmean", 35, 45),
]
read_latitude_min = 35
read_latitude_max = 45
lags = np.arange(-20, 21, 1)

os.makedirs(output_dir, exist_ok=True)

samples = pd.read_csv(sample_file)
samples = samples[
    (samples["region"] == reference_region)
    & (samples["sample_type"] == sample_type)
]
event_ordinals = np.unique(samples["ordinal"].values.astype(np.int32))
target_ordinals = {int(lag): event_ordinals + int(lag) for lag in lags}
all_needed_ordinals = np.unique(np.concatenate(list(target_ordinals.values())))
ordinal_to_subset_index = {ordinal: index for index, ordinal in enumerate(all_needed_ordinals)}


def read_latitude_union(filename, variable):
    dataset = xr.open_dataset(filename)
    latitude_indices = np.where(
        (dataset.lat.values >= read_latitude_min) & (dataset.lat.values <= read_latitude_max)
    )[0]
    file_ordinals = (
        dataset.time.dt.year.values.astype(np.int32) * 365
        + dataset.time.dt.dayofyear.values.astype(np.int32) - 1
    )
    ordinal_to_file_index = {ordinal: index for index, ordinal in enumerate(file_ordinals)}
    time_indices = np.array(
        [ordinal_to_file_index[int(value)] for value in all_needed_ordinals], dtype=np.int32
    )
    start = time.time()
    values = dataset[variable].isel(time=time_indices, lat=latitude_indices).load().values.astype(np.float32)
    print(
        variable + " single 35-45N union read minutes:",
        round((time.time() - start) / 60, 2), flush=True,
    )
    return values, dataset.lon.values, dataset.lat.values[latitude_indices]


print("Run:", run, flush=True)
print("Sample type:", sample_type, flush=True)
print("Reference region:", reference_region, flush=True)
print(
    "Unique >20% focus-region " + reference_kind + " reference days:",
    len(event_ordinals), flush=True,
)
print("Lag-date requests before union:", len(event_ordinals) * len(lags), flush=True)
print("Unique dates read once per variable:", len(all_needed_ordinals), flush=True)

trefht_subset, lon, loaded_latitudes = read_latitude_union(trefht_file, "TREFHT")
z500_subset, z500_lon, z500_latitudes = read_latitude_union(z500_file, "Z500")
if not np.array_equal(lon, z500_lon) or not np.array_equal(loaded_latitudes, z500_latitudes):
    raise ValueError("TREFHT and Z500 grids differ")

if run == "coupled":
    sst_subset, sst_lon, sst_latitudes = read_latitude_union(sst_file, "SST")
    if not np.array_equal(lon, sst_lon) or not np.array_equal(loaded_latitudes, sst_latitudes):
        raise ValueError("TREFHT and SST grids differ")
    ocean_grid_mask = np.isfinite(sst_subset[0])
else:
    sst_data = xr.open_dataset(sst_file)
    sst_latitude_indices = np.where(
        (sst_data.lat.values >= read_latitude_min) & (sst_data.lat.values <= read_latitude_max)
    )[0]
    sst_snapshot = sst_data["SST"].isel(time=0, lat=sst_latitude_indices).load().values
    ocean_grid_mask = np.isfinite(sst_snapshot)
    sst_subset = None

for latitude_name, latitude_south, latitude_north in latitude_variants:
    latitude_indices = np.where(
        (loaded_latitudes >= latitude_south) & (loaded_latitudes <= latitude_north)
    )[0]
    selected_latitudes = loaded_latitudes[latitude_indices]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        land_trefht_subset = np.nanmean(
            np.where(
                ocean_grid_mask[None, latitude_indices, :], np.nan,
                trefht_subset[:, latitude_indices, :],
            ), axis=1,
        )
        z500_latitude_subset = np.nanmean(z500_subset[:, latitude_indices, :], axis=1)
        if run == "coupled":
            ocean_sst_subset = np.nanmean(
                np.where(
                    ocean_grid_mask[None, latitude_indices, :],
                    sst_subset[:, latitude_indices, :], np.nan,
                ), axis=1,
            )

    trefht_composite = np.empty((len(lags), len(lon)), dtype=np.float32)
    z500_composite = np.empty_like(trefht_composite)
    sst_composite = np.empty_like(trefht_composite) if run == "coupled" else None
    for lag_index, lag in enumerate(lags):
        indices = np.array([
            ordinal_to_subset_index[int(value)] for value in target_ordinals[int(lag)]
        ], dtype=np.int32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            trefht_composite[lag_index] = np.nanmean(land_trefht_subset[indices], axis=0)
            z500_composite[lag_index] = np.nanmean(z500_latitude_subset[indices], axis=0)
            if run == "coupled":
                sst_composite[lag_index] = np.nanmean(ocean_sst_subset[indices], axis=0)

    output_file = (
        output_dir + "/LENS_" + run + "_Hovmoller_" + latitude_name
        + "_TREFHT_SST_Z500_" + sample_tag + "_lag-20to20.npz"
    )
    output = {
        "lags": lags, "lon": lon, "latitudes_used": selected_latitudes,
        "number_focus_LHW_days": np.int32(len(event_ordinals)),
        "sample_type": np.array(sample_type),
        "reference_region": np.array(reference_region),
        "reference_heatwave_type": np.array(reference_kind),
        "event_day_ordinals": event_ordinals,
        "trefht_anomaly_composite_k": trefht_composite,
        "z500_anomaly_composite_m": z500_composite,
    }
    if run == "coupled":
        output["sst_anomaly_composite_c"] = sst_composite
    np.savez_compressed(output_file, **output)

    print("Saved:", output_file, flush=True)
