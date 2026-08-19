#!/usr/bin/env python3
"""Zonal Fourier spectrum of onset-composite global Z500 anomalies."""

from pathlib import Path
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr


ROOT = Path("./Data_preprocess/Outputs/LENS")
SEGMENT_ROOT = ROOT / "GlobalZonalSegments"
ANOMALY_DIR = ROOT / "Anomaly"
HOV_DIR = Path("./Circulation/LENS/Outputs/Hovmoller")
FIGURE_DIR = Path("./ZonalWavenumber/Figures")
OUTPUT_DIR = Path("./ZonalWavenumber")
REFERENCE_REGION = os.environ.get("ZW_REFERENCE_REGION", "CONUS")
if REFERENCE_REGION not in ["CONUS", "North Pacific"]:
    raise ValueError("ZW_REFERENCE_REGION must be CONUS or North Pacific")
IS_MHW = REFERENCE_REGION == "North Pacific"
TAG = (
    "NP_focusMHW20pct_onset_only_lag-20to20"
    if IS_MHW else "focusHW20pct_onset_only_lag-20to20"
)
RUNS = ["coupled"] if IS_MHW else ["coupled", "fixed"]
REFERENCE_FILE_TAG = "NP_focusMHW20pct" if IS_MHW else "focusHW20pct"
REFERENCE_TITLE = "North Pacific MHW" if IS_MHW else "CONUS LHW"
LAGS = np.arange(-10, 11, dtype=np.int32)
LAT_SOUTH, LAT_NORTH = 35, 45
MAX_WAVENUMBER = 10


def ordinals(time):
    return (
        time.dt.year.values.astype(np.int32) * 365
        + time.dt.dayofyear.values.astype(np.int32) - 1
    )


def onset_composites(run):
    source = np.load(
        HOV_DIR / f"LENS_{run}_Hovmoller_35N_45Nmean_TREFHT_SST_Z500_{TAG}.npz"
    )
    events = source["event_day_ordinals"].astype(np.int32)
    targets = {int(lag): events + lag for lag in LAGS}
    needed = np.unique(np.concatenate(list(targets.values())))

    climatology_file = (
        ANOMALY_DIR
        / f"LENS_Z500_{run}_global_zonal_anomaly_monthly_climatology_"
          "0402_2200_lat20N_70N_1dg.nc"
    )
    with xr.open_dataset(climatology_file) as climatology_ds:
        latitude_indices = np.where(
            (climatology_ds.lat.values >= LAT_SOUTH)
            & (climatology_ds.lat.values <= LAT_NORTH)
        )[0]
        climatology = climatology_ds["Z500"].isel(lat=latitude_indices).load().values
        lon = climatology_ds.lon.values

    sums = {int(lag): np.zeros(len(lon), dtype=np.float64) for lag in LAGS}
    counts = {int(lag): 0 for lag in LAGS}
    segment_dir = (
        SEGMENT_ROOT / f"Z500_{run}_0402_2200" / "subtract_global_zonal_mean"
    )
    for filename in sorted(segment_dir.glob("Z500_zonal_*.nc")):
        with xr.open_dataset(filename) as ds:
            file_ordinals = ordinals(ds.time)
            selected_indices = np.where(np.isin(file_ordinals, needed))[0]
            if not len(selected_indices):
                continue
            selected_ordinals = file_ordinals[selected_indices]
            selected_months = ds.time.dt.month.values[selected_indices].astype(np.int16)
            values = (
                ds["Z500"].isel(time=selected_indices, lat=latitude_indices).load().values
                - climatology[selected_months - 1]
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                values = np.nanmean(values, axis=1)
            lookup = {int(value): index for index, value in enumerate(selected_ordinals)}
            for lag in LAGS:
                available = [lookup[int(value)] for value in targets[int(lag)] if int(value) in lookup]
                if available:
                    sums[int(lag)] += np.nansum(values[available], axis=0)
                    counts[int(lag)] += len(available)

    expected = len(events)
    if any(counts[int(lag)] != expected for lag in LAGS):
        raise ValueError(f"Incomplete {run} samples: expected {expected}, got {counts}")
    composites = np.stack([sums[int(lag)] / counts[int(lag)] for lag in LAGS])
    composites -= composites.mean(axis=1, keepdims=True)
    amplitudes = 2.0 * np.abs(np.fft.rfft(composites, axis=1)) / composites.shape[1]
    amplitudes[:, 0] *= 0.5
    return lon, events, composites, amplitudes


OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
results = {}
for run in RUNS:
    lon, events, composites, amplitudes = onset_composites(run)
    results[run] = amplitudes
    np.savez_compressed(
        OUTPUT_DIR / f"LENS_{run}_Z500_{REFERENCE_FILE_TAG}_onset_composite_zonal_spectrum_35N_45Nmean.npz",
        lon=lon, lags=LAGS, event_day_ordinals=events,
        z500_composite_m=composites, fourier_amplitude_m=amplitudes,
        wavenumber=np.arange(amplitudes.shape[1]),
    )

fig, axes = plt.subplots(
    2, len(RUNS), figsize=(7 * len(RUNS), 9), constrained_layout=True,
    squeeze=False,
)
for column, run in enumerate(RUNS):
    amplitudes = results[run]
    lag0 = amplitudes[np.where(LAGS == 0)[0][0]]
    axes[0, column].bar(
        np.arange(1, MAX_WAVENUMBER + 1), lag0[1:MAX_WAVENUMBER + 1],
        color="#4c78a8" if run == "coupled" else "#e45756",
    )
    axes[0, column].set_xticks(np.arange(1, MAX_WAVENUMBER + 1))
    axes[0, column].set_xlabel("Zonal wavenumber")
    axes[0, column].set_ylabel("Fourier amplitude (m)")
    axes[0, column].set_title(
        f"{'Fully-coupled' if run == 'coupled' else 'Fixed-SST'} CESM, lag 0"
    )
    image = axes[1, column].pcolormesh(
        np.arange(1, MAX_WAVENUMBER + 1), LAGS,
        amplitudes[:, 1:MAX_WAVENUMBER + 1], shading="nearest", cmap="magma",
    )
    axes[1, column].set_xticks(np.arange(1, MAX_WAVENUMBER + 1))
    axes[1, column].set_xlabel("Zonal wavenumber")
    axes[1, column].set_ylabel("Time lag (days)")
    axes[1, column].axhline(0, color="white", linewidth=1, linestyle="--")
    fig.colorbar(image, ax=axes[1, column], label="Fourier amplitude (m)")

fig.suptitle(
    "Zonal Fourier spectrum of global 35–45°N-mean Z500 anomaly composites "
    f"relative to {REFERENCE_TITLE} onset"
)
figure_file = FIGURE_DIR / f"LENS_Z500_zonal_Fourier_spectrum_35N_45Nmean_{REFERENCE_FILE_TAG}_onset_lag-10to10.png"
fig.savefig(figure_file, dpi=200, bbox_inches="tight", facecolor="white")
plt.close(fig)

for run in RUNS:
    lag0 = results[run][np.where(LAGS == 0)[0][0]]
    order = np.argsort(lag0[1:MAX_WAVENUMBER + 1])[::-1] + 1
    print(run, "lag-0 leading wavenumbers:", [(int(k), round(float(lag0[k]), 2)) for k in order[:5]])
    for lag in [-5, 0, 5]:
        spectrum = results[run][np.where(LAGS == lag)[0][0]]
        print(run, "lag", lag, "dominant k1-10:", int(np.argmax(spectrum[1:11]) + 1))
print("Saved:", figure_file)
