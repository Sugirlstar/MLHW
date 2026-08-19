#!/usr/bin/env python3
"""Zonal Fourier spectrum of ERA5 Z500 anomalies around CONUS LHW onset."""

from pathlib import Path
import os

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


INPUT_FILE = Path(
    "/scratch/bell/hu1029/Data/processed/"
    "ERA5_Z500anomaly_subtractseasonal_6hr_1979_2021_1dg.nc"
)
SAMPLE_FILE = Path(
    "./Circulation/"
    "Z500_composite_focusHW_sample_dates.csv"
)
OUTPUT_DIR = Path("./ZonalWavenumber")
FIGURE_DIR = Path("./ZonalWavenumber/Figures")
LAGS = np.arange(-10, 11, dtype=np.int16)
LAT_SOUTH, LAT_NORTH = 35, 45
MAX_WAVENUMBER = 10
REFERENCE_REGION = os.environ.get("ZW_REFERENCE_REGION", "CONUS")
if REFERENCE_REGION not in ["CONUS", "North Pacific"]:
    raise ValueError("ZW_REFERENCE_REGION must be CONUS or North Pacific")
IS_MHW = REFERENCE_REGION == "North Pacific"
REFERENCE_FILE_TAG = "NP_focusMHW20pct" if IS_MHW else "focusHW20pct"
REFERENCE_TITLE = "North Pacific MHW" if IS_MHW else "CONUS LHW"


def decode_hours_since_1900(hours):
    return np.datetime64("1900-01-01T00", "h") + hours.astype("timedelta64[h]")


samples = pd.read_csv(SAMPLE_FILE)
events = pd.to_datetime(
    samples.loc[
        (samples["region"] == REFERENCE_REGION)
        & (samples["sample_type"] == "onset_only"),
        "date",
    ]
).values.astype("datetime64[D]")
events = np.unique(events)
targets = {int(lag): events + np.timedelta64(int(lag), "D") for lag in LAGS}
needed_dates = np.unique(np.concatenate(list(targets.values())))

with h5py.File(INPUT_FILE, "r") as dataset:
    lon = dataset["lon"][:]
    lat = dataset["lat"][:]
    times = decode_hours_since_1900(dataset["time"][:])
    dates = times.astype("datetime64[D]")
    latitude_indices = np.where((lat >= LAT_SOUTH) & (lat <= LAT_NORTH))[0]
    time_indices = np.where(np.isin(dates, needed_dates))[0]
    # h5py reads the selected 6-hourly records once; this is much smaller than
    # loading the 16-GB global file into memory.
    values = dataset["z"][time_indices, latitude_indices[0]:latitude_indices[-1] + 1, :]

selected_dates = dates[time_indices]
with np.errstate(invalid="ignore"):
    latitude_mean = np.nanmean(values, axis=1)

composites = np.empty((len(LAGS), len(lon)), dtype=np.float64)
sample_counts = np.empty(len(LAGS), dtype=np.int32)
for lag_index, lag in enumerate(LAGS):
    selected = np.isin(selected_dates, targets[int(lag)])
    # Each event day contributes all four 00/06/12/18 UTC analyses, which is
    # equivalent to daily averaging before compositing.
    sample_counts[lag_index] = np.unique(selected_dates[selected]).size
    composites[lag_index] = np.nanmean(latitude_mean[selected], axis=0)

if np.any(sample_counts != len(events)):
    raise ValueError(f"Incomplete ERA5 samples: expected {len(events)}, got {sample_counts}")

# Removing the longitude mean changes only k=0 and makes that fact explicit.
composites -= composites.mean(axis=1, keepdims=True)
amplitudes = 2.0 * np.abs(np.fft.rfft(composites, axis=1)) / composites.shape[1]
amplitudes[:, 0] *= 0.5

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
output_file = OUTPUT_DIR / f"ERA5_Z500_{REFERENCE_FILE_TAG}_onset_composite_zonal_spectrum_35N_45Nmean.npz"
np.savez_compressed(
    output_file, lon=lon, lags=LAGS, event_dates=events,
    sample_counts=sample_counts, z500_composite_m=composites,
    fourier_amplitude_m=amplitudes,
    wavenumber=np.arange(amplitudes.shape[1]),
)

lag0 = amplitudes[np.where(LAGS == 0)[0][0]]
fig, axes = plt.subplots(2, 1, figsize=(9, 9), constrained_layout=True)
axes[0].bar(
    np.arange(1, MAX_WAVENUMBER + 1), lag0[1:MAX_WAVENUMBER + 1],
    color="#59a14f",
)
axes[0].set_xticks(np.arange(1, MAX_WAVENUMBER + 1))
axes[0].set_xlabel("Zonal wavenumber")
axes[0].set_ylabel("Fourier amplitude (m)")
axes[0].set_title(f"ERA5, lag 0 (N={len(events)} {REFERENCE_TITLE} onset events)")
image = axes[1].pcolormesh(
    np.arange(1, MAX_WAVENUMBER + 1), LAGS,
    amplitudes[:, 1:MAX_WAVENUMBER + 1], shading="nearest", cmap="magma",
)
axes[1].set_xticks(np.arange(1, MAX_WAVENUMBER + 1))
axes[1].set_xlabel("Zonal wavenumber")
axes[1].set_ylabel("Time lag (days)")
axes[1].axhline(0, color="white", linewidth=1, linestyle="--")
fig.colorbar(image, ax=axes[1], label="Fourier amplitude (m)")
fig.suptitle(
    "Zonal Fourier spectrum of global 35–45°N-mean ERA5 Z500 anomaly "
    f"composites relative to {REFERENCE_TITLE} onset"
)
figure_file = FIGURE_DIR / f"ERA5_Z500_zonal_Fourier_spectrum_35N_45Nmean_{REFERENCE_FILE_TAG}_onset_lag-10to10.png"
fig.savefig(figure_file, dpi=200, bbox_inches="tight", facecolor="white")
plt.close(fig)

order = np.argsort(lag0[1:MAX_WAVENUMBER + 1])[::-1] + 1
print("ERA5", REFERENCE_TITLE, "onset events:", len(events))
print("ERA5 lag-0 leading wavenumbers:", [(int(k), round(float(lag0[k]), 2)) for k in order[:5]])
for lag in [-5, 0, 5]:
    spectrum = amplitudes[np.where(LAGS == lag)[0][0]]
    print("ERA5 lag", lag, "dominant k1-10:", int(np.argmax(spectrum[1:11]) + 1))
print("Saved:", output_file)
print("Saved:", figure_file)
