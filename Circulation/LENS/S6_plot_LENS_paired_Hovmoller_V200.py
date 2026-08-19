#!/usr/bin/env python3
"""Paired Hovmoller plots with V200-anomaly rather than Z500 contours."""

from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import xarray as xr


DATA_DIR = Path("./Circulation/LENS/Outputs/Hovmoller")
ANOMALY_DIR = Path("./Data_preprocess/Outputs/LENS/Anomaly")
FIGURE_DIR = Path("./Circulation/LENS/Figures/Hovmoller")
TAG = "focusHW20pct_onset_only_lag-20to20"
LAGS = np.arange(-20, 21)
LATITUDE_VARIANTS = [
    ("40N", 40, 40, "40N"),
]


def longitude_label(value, position):
    if value == 180:
        return "180°"
    return f"{int(value)}°E" if value < 180 else f"{int(360 - value)}°W"


def composite_v200(run, event_ordinals, latitude_south, latitude_north):
    filename = (
        ANOMALY_DIR
        / f"LENS_V200anomaly_{run}_subtract_global_zonal_seasonal_"
          "0402_2200_lon130E_70W_lat20N_70N_daily_1dg.nc"
    )
    target = {int(lag): event_ordinals + int(lag) for lag in LAGS}
    needed = np.unique(np.concatenate(list(target.values())))
    needed_lookup = {int(value): index for index, value in enumerate(needed)}

    ds = xr.open_dataset(filename)
    file_ordinals = (
        ds.time.dt.year.values.astype(np.int32) * 365
        + ds.time.dt.dayofyear.values.astype(np.int32) - 1
    )
    file_lookup = {int(value): index for index, value in enumerate(file_ordinals)}
    time_indices = np.array([file_lookup[int(value)] for value in needed])
    latitude_indices = np.where(
        (ds.lat.values >= latitude_south) & (ds.lat.values <= latitude_north)
    )[0]
    if not len(latitude_indices):
        raise ValueError(f"No V200 latitudes in {latitude_south}–{latitude_north}N")
    values = ds["V200"].isel(time=time_indices, lat=latitude_indices).load().values
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        values = np.nanmean(values, axis=1)
    lon = ds.lon.values
    ds.close()

    composite = np.empty((len(LAGS), len(lon)), dtype=np.float32)
    for lag_index, lag in enumerate(LAGS):
        indices = np.array([needed_lookup[int(value)] for value in target[int(lag)]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            composite[lag_index] = np.nanmean(values[indices], axis=0)
    return lon, composite


for latitude_name, latitude_south, latitude_north, latitude_title in LATITUDE_VARIANTS:
    background = {}
    v200 = {}
    for run in ["coupled", "fixed"]:
        source = np.load(
            DATA_DIR / f"LENS_{run}_Hovmoller_{latitude_name}_TREFHT_SST_Z500_{TAG}.npz"
        )
        event_ordinals = source["event_day_ordinals"].astype(np.int32)
        background[run] = {
            "n": len(event_ordinals),
            "lon": source["lon"],
            "trefht": source["trefht_anomaly_composite_k"],
        }
        if run == "coupled":
            background[run]["sst"] = source["sst_anomaly_composite_c"]
        v200_file = DATA_DIR / f"LENS_{run}_Hovmoller_{latitude_name}_V200_{TAG}.npz"
        if v200_file.exists():
            saved_v200 = np.load(v200_file)
            vlon = saved_v200["lon"]
            v200[run] = saved_v200["v200_anomaly_composite_ms"]
        else:
            vlon, v200[run] = composite_v200(
                run, event_ordinals, latitude_south, latitude_north
            )
            np.savez_compressed(
                v200_file,
                lon=vlon, lags=LAGS, event_day_ordinals=event_ordinals,
                latitudes_used=np.arange(latitude_south, latitude_north + 1),
                v200_anomaly_composite_ms=v200[run],
            )
        if not np.array_equal(vlon, background[run]["lon"]):
            raise ValueError(f"Longitude mismatch for {run}, {latitude_name}")

    # One shared symmetric V200 contour scale allows a direct panel comparison.
    maximum = max(float(np.nanmax(np.abs(v200[run]))) for run in v200)
    step = max(0.1, np.ceil(maximum / 5 / 0.1) * 0.1)
    v200_levels = np.arange(-5 * step, 5 * step + step / 2, step)
    v200_levels = v200_levels[np.abs(v200_levels) > step / 10]

    fig = plt.figure(figsize=(17, 12), constrained_layout=True)
    grid = fig.add_gridspec(2, 3, width_ratios=[1, 0.025, 0.025], hspace=0.06, wspace=0.08)
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0])]

    coupled_trefht = axes[0].contourf(
    background["coupled"]["lon"], LAGS, background["coupled"]["trefht"],
    levels=30, cmap="PiYG_r", extend="both",
)
    coupled_sst = axes[0].contourf(
    background["coupled"]["lon"], LAGS, background["coupled"]["sst"],
    levels=30, cmap="coolwarm", extend="both",
)
    fixed_trefht = axes[1].contourf(
    background["fixed"]["lon"], LAGS, background["fixed"]["trefht"],
    levels=30, cmap="PiYG_r", extend="both",
)
    for ax, run in zip(axes, ["coupled", "fixed"]):
        contours = ax.contour(
        background[run]["lon"], LAGS, v200[run], levels=v200_levels,
        colors="black", linewidths=1.8,
    )
        ax.clabel(contours, inline=True, fontsize=14, fmt="%.1f")
        ax.set_xlim(
            142 if latitude_name == "40N" else background[run]["lon"].min(),
            285 if latitude_name == "40N" else background[run]["lon"].max(),
        )
        ax.set_ylim(-20, 20)
        ax.set_ylabel("Time lag (days)", fontsize=20)
        ax.tick_params(axis="both", labelsize=17, width=1.4, length=7)
        ax.xaxis.set_major_formatter(FuncFormatter(longitude_label))
        ax.axhline(0, color="gray", linewidth=1.5, linestyle="--", zorder=10)
        if latitude_name == "40N":
            ax.set_xticks([160, 180, 200, 220, 240, 260, 280])

    axes[0].set_title(f"(a) Fully-coupled CESM, N={background['coupled']['n']}", fontsize=21, loc="left")
    axes[1].set_title(f"(b) Fixed-SST CESM, N={background['fixed']['n']}", fontsize=21, loc="left")
    axes[0].tick_params(axis="x", labelbottom=(latitude_name == "40N"))
    axes[1].set_xlabel("Longitude", fontsize=20)

    sst_cax = fig.add_subplot(grid[0, 1])
    coupled_trefht_cax = fig.add_subplot(grid[0, 2])
    fig.add_subplot(grid[1, 1]).axis("off")
    fixed_trefht_cax = fig.add_subplot(grid[1, 2])
    colorbars = [
    fig.colorbar(coupled_sst, cax=sst_cax),
    fig.colorbar(coupled_trefht, cax=coupled_trefht_cax),
    fig.colorbar(fixed_trefht, cax=fixed_trefht_cax),
]
    colorbars[0].set_label("SST anomaly (°C)", fontsize=19)
    colorbars[1].set_label("TREFHT anomaly (K)", fontsize=19)
    colorbars[2].set_label("TREFHT anomaly (K)", fontsize=19)
    for colorbar in colorbars:
        colorbar.ax.tick_params(labelsize=16)

    fig.suptitle(
    "Hovmöller composites relative to >20% CONUS focus-region LHW onset days, "
        f"{latitude_title} (black contours: V200 anomaly, m s⁻¹)", fontsize=23,
    )
    output = FIGURE_DIR / f"LENS_paired_Hovmoller_{latitude_name}_TREFHT_SST_V200_{TAG}.png"
    fig.savefig(output, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(latitude_name, "V200 contour levels:", v200_levels, flush=True)
    print("Saved:", output, flush=True)
