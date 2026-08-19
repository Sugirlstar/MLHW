#!/usr/bin/env python3
"""Save full-domain daily SST and T2m anomalies based on 1982-2021 climatology."""

import os
import numpy as np
import pandas as pd
import xarray as xr


# Parameters
cases = ["SST", "T2m"]
task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
case = cases[task_id]

start_year = 1982
end_year = 2021

if case == "SST":
    input_file = "./Data_preprocess/Outputs/OISST_SST_mean_1981_2024_lon130E_70W_lat20N_70N_1dg.nc"
    variable_name = "sst"
    anomaly_name = "SST_anomaly"
    output_file = "./Detection/Outputs/OISST_SSTanomaly_daily_1982_2021_lon130E_70W_lat20N_70N_1dg.nc"
else:
    input_file = "./Data_preprocess/Outputs/ERA5_T2m_daily_1deg_lon130E_70W_lat20N_70N_1979_2024.nc"
    variable_name = "t2m"
    anomaly_name = "T2m_anomaly"
    output_file = "./Detection/Outputs/ERA5_T2manomaly_daily_1982_2021_lon130E_70W_lat20N_70N_1dg.nc"


if os.path.exists(output_file):
    raise FileExistsError("Output already exists; refusing to overwrite: " + output_file)

print("Reading:", input_file, flush=True)
dataset = xr.open_dataset(input_file)

if "time" not in dataset.coords and "valid_time" in dataset.coords:
    dataset = dataset.rename({"valid_time": "time"})

temperature = dataset[variable_name]
temperature = temperature.sel(time=slice(f"{start_year}-01-01", f"{end_year}-12-31"))
temperature = temperature.transpose("time", "lat", "lon").load()
dataset.close()

dates = pd.DatetimeIndex(temperature.time.values)
calendar_day = (dates.month * 100 + dates.day).astype(np.int16)
unique_calendar_days = np.unique(calendar_day)

values = temperature.values.astype(np.float32)
climatology = np.full(
    (len(unique_calendar_days), len(temperature.lat), len(temperature.lon)),
    np.nan,
    dtype=np.float32,
)
anomaly = np.full(values.shape, np.nan, dtype=np.float32)

for i, day in enumerate(unique_calendar_days):
    indices = np.where(calendar_day == day)[0]
    climatology[i] = np.nanmean(values[indices], axis=0).astype(np.float32)
    anomaly[indices] = values[indices] - climatology[i]

output = xr.Dataset(
    data_vars={
        anomaly_name: (
            ("time", "lat", "lon"),
            anomaly,
            {
                "long_name": f"Daily {case} anomaly from the 1982-2021 calendar-day climatology",
                "units": temperature.attrs.get("units", "K"),
            },
        ),
        "climatological_mean": (
            ("calendar_day", "lat", "lon"),
            climatology,
            {
                "long_name": f"1982-2021 calendar-day mean {case}",
                "units": temperature.attrs.get("units", "K"),
            },
        ),
    },
    coords={
        "time": temperature.time.values,
        "calendar_day": unique_calendar_days,
        "lat": temperature.lat.values,
        "lon": temperature.lon.values,
    },
    attrs={
        "source_file": input_file,
        "climatology_period": "1982-2021",
        "anomaly_definition": "value minus the mean of the same month and day over 1982-2021",
        "spatial_domain": "complete spatial domain of the input file",
        "february_29": "retained and referenced to its own 1982-2021 February-29 mean",
    },
)

encoding = {
    anomaly_name: {
        "dtype": "float32",
        "zlib": True,
        "complevel": 4,
        "shuffle": True,
        "chunksizes": (31, len(temperature.lat), len(temperature.lon)),
    },
    "climatological_mean": {
        "dtype": "float32",
        "zlib": True,
        "complevel": 4,
        "shuffle": True,
        "chunksizes": (31, len(temperature.lat), len(temperature.lon)),
    },
}

print("Writing:", output_file, flush=True)
output.to_netcdf(output_file, format="NETCDF4", encoding=encoding)
output.close()

check = xr.open_dataset(output_file)
print(check, flush=True)
print("Time:", str(check.time.values[0]), "to", str(check.time.values[-1]), flush=True)
print("Anomaly maximum absolute calendar-day mean:",
      float(abs(check[anomaly_name].groupby("time.month").mean()).max()), flush=True)
check.close()
