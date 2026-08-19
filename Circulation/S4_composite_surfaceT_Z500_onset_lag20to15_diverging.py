#!/usr/bin/env python3
"""Diverging-color composite variant for lags -20 to +15 days."""

import os
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import cartopy.crs as ccrs
import cartopy.feature as cfeature


# =============================================================================
# Parameters
# =============================================================================

np_anomaly_file = "./Detection/Outputs/OISST_SSTanomaly_daily_1982_2021_lon130E_70W_lat20N_70N_1dg.nc"
conus_anomaly_file = "./Detection/Outputs/ERA5_T2manomaly_daily_1982_2021_lon130E_70W_lat20N_70N_1dg.nc"
z500_anomaly_file = "./Circulation/ERA5_Z500anomaly_subtractseasonal_daily_1deg_lon130E_70W_lat20N_70N_1979_2021.nc"
sample_file = "./Circulation/Z500_composite_focusHW_sample_dates.csv"
focus_box_file = "./MCA/HW_focus_regions_lag00_mode1_thresholds0p4_0p5_0p6.csv"

output_file = "./Circulation/surfaceT_Z500anomaly_composites_focusHW_onset_lag-20to15_step05_diverging.npz"
figure_dir = "./Circulation/Figures"

focus_threshold = 0.5
focus_variation = 0
use_full_domain = True
lags = np.arange(-20, 16, 5)
sst_anomaly_min_c = -1.4
sst_anomaly_max_c = 1.4
sst_anomaly_interval_c = 0.2
t2m_anomaly_min_c = -2.4
t2m_anomaly_max_c = 2.4
t2m_anomaly_interval_c = 0.3
z500_contour_interval_m = 5
z500_contour_limit_m = 50
dpi = 250

if use_full_domain:
    output_figure = figure_dir + "/surfaceT_Z500anomaly_composite_focusHW_onset_lag-20to15_step05_diverging_full_domain.png"
else:
    output_figure = figure_dir + "/surfaceT_Z500anomaly_composite_focusHW_onset_regional_domains.png"


os.makedirs(os.path.dirname(output_figure), exist_ok=True)

samples = pd.read_csv(sample_file)
samples["date"] = pd.to_datetime(samples["date"])
np_onsets = pd.DatetimeIndex(samples[
    (samples["region"] == "North Pacific")
    & (samples["sample_type"] == "onset_only")
]["date"].drop_duplicates()).sort_values()
conus_onsets = pd.DatetimeIndex(samples[
    (samples["region"] == "CONUS")
    & (samples["sample_type"] == "onset_only")
]["date"].drop_duplicates()).sort_values()

np_data = xr.open_dataset(np_anomaly_file)
conus_data = xr.open_dataset(conus_anomaly_file)
z500_data = xr.open_dataset(z500_anomaly_file)

np_dates = np_data["time"].values.astype("datetime64[D]")
conus_dates = conus_data["time"].values.astype("datetime64[D]")
z500_dates = z500_data["time"].values.astype("datetime64[D]")
np_date_to_index = {date: index for index, date in enumerate(np_dates)}
conus_date_to_index = {date: index for index, date in enumerate(conus_dates)}
z500_date_to_index = {date: index for index, date in enumerate(z500_dates)}

np_sst_anomaly = np_data["SST_anomaly"]
conus_t2m_anomaly = conus_data["T2m_anomaly"]
z500 = z500_data["z"]

sst_composite = np.empty(
    (2, len(lags), len(np_data["lat"]), len(np_data["lon"])), dtype=np.float32
)
t2m_composite = np.empty_like(sst_composite)
z500_composite = np.empty(
    (2, len(lags), len(z500_data["lat"]), len(z500_data["lon"])), dtype=np.float32
)
sample_sizes = np.empty((2, len(lags)), dtype=np.int32)

for region_index, onsets in enumerate([np_onsets, conus_onsets]):
    for lag_index, lag in enumerate(lags):
        shifted_dates = onsets + pd.to_timedelta(int(lag), unit="D")
        sst_indices = [
            np_date_to_index[date.to_datetime64()] for date in shifted_dates
        ]
        t2m_indices = [
            conus_date_to_index[date.to_datetime64()] for date in shifted_dates
        ]
        z500_indices = [
            z500_date_to_index[date.to_datetime64()] for date in shifted_dates
        ]
        sst_composite[region_index, lag_index] = np.nanmean(
            np_sst_anomaly.isel(time=sst_indices).values, axis=0
        )
        t2m_composite[region_index, lag_index] = np.nanmean(
            conus_t2m_anomaly.isel(time=t2m_indices).values, axis=0
        )
        z500_composite[region_index, lag_index] = (
            z500.isel(time=z500_indices).mean("time").values
        )
        sample_sizes[region_index, lag_index] = len(shifted_dates)

np.savez_compressed(
    output_file,
    lags=lags,
    sample_sizes=sample_sizes,
    np_onset_sst_anomaly_composite_c=sst_composite[0],
    np_onset_t2m_anomaly_composite_c=t2m_composite[0],
    conus_onset_sst_anomaly_composite_c=sst_composite[1],
    conus_onset_t2m_anomaly_composite_c=t2m_composite[1],
    np_z500_anomaly_composite_m=z500_composite[0],
    conus_z500_anomaly_composite_m=z500_composite[1],
    np_lat=np_data["lat"].values, np_lon=np_data["lon"].values,
    conus_lat=conus_data["lat"].values, conus_lon=conus_data["lon"].values,
    z500_lat=z500_data["lat"].values, z500_lon=z500_data["lon"].values,
)


# =============================================================================
# Figure
# =============================================================================

boxes = pd.read_csv(focus_box_file)
boxes = boxes[
    (boxes["normalized_loading_threshold"] == focus_threshold)
    & (boxes["variation"] == focus_variation)
]
z500_levels = np.arange(
    -z500_contour_limit_m, z500_contour_limit_m + z500_contour_interval_m,
    z500_contour_interval_m,
)
z500_levels = z500_levels[z500_levels != 0]

fig, axes = plt.subplots(
    len(lags), 2, figsize=(14, 3.0 * len(lags)),
    subplot_kw={"projection": ccrs.PlateCarree(central_longitude=180)},
    constrained_layout=True,
)

sst_shading = None
t2m_shading = None
for lag_index, lag in enumerate(lags):
    for region_index, region in enumerate(["North Pacific", "CONUS"]):
        ax = axes[lag_index, region_index]
        if region_index == 0:
            extent = [130, 290, 20, 70] if use_full_domain else [130, 235, 20, 65]
            title_name = "NP HW onset"
        else:
            extent = [130, 290, 20, 70] if use_full_domain else [235, 290, 24, 50]
            title_name = "CONUS HW onset"

        sst_field = sst_composite[region_index, lag_index]
        land_t2m_field = np.where(
            np.isfinite(sst_field), np.nan, t2m_composite[region_index, lag_index]
        )
        sst_shading = ax.contourf(
            np_data["lon"], np_data["lat"], sst_field,
            levels=np.arange(
                sst_anomaly_min_c,
                sst_anomaly_max_c + sst_anomaly_interval_c / 2,
                sst_anomaly_interval_c,
            ),
            cmap="coolwarm", extend="both", transform=ccrs.PlateCarree(),
        )
        t2m_shading = ax.contourf(
            conus_data["lon"], conus_data["lat"], land_t2m_field,
            levels=np.arange(
                t2m_anomaly_min_c,
                t2m_anomaly_max_c + t2m_anomaly_interval_c / 2,
                t2m_anomaly_interval_c,
            ),
            cmap="PiYG_r", extend="both",
            transform=ccrs.PlateCarree(),
        )
        contours = ax.contour(
            z500_data["lon"], z500_data["lat"],
            z500_composite[region_index, lag_index],
            levels=z500_levels, colors="black", linewidths=0.75,
            transform=ccrs.PlateCarree(),
        )
        ax.clabel(contours, fontsize=6, inline=True, fmt="%d")
        ax.coastlines(linewidth=0.65, color="0.35")
        ax.add_feature(cfeature.BORDERS, linewidth=0.4, edgecolor="0.45")
        ax.add_feature(cfeature.STATES, linewidth=0.25, edgecolor="0.55")
        ax.set_extent(extent, crs=ccrs.PlateCarree())
        gridlines = ax.gridlines(
            draw_labels=True, linewidth=0.25, color="gray", alpha=0.45,
            linestyle="--",
        )
        gridlines.top_labels = False
        gridlines.right_labels = False
        box = boxes[boxes["region"] == region].iloc[0]
        ax.add_patch(mpatches.Rectangle(
            (box["box_west_degE"], box["box_south_degN"]),
            box["box_east_degE"] - box["box_west_degE"],
            box["box_north_degN"] - box["box_south_degN"],
            fill=False, edgecolor="limegreen", linewidth=1.4,
            transform=ccrs.PlateCarree(), zorder=10,
        ))
        ax.set_title(
            title_name + ", lag " + ("+" if lag > 0 else "") + str(lag)
            + " days (N=" + str(sample_sizes[region_index, lag_index]) + ")",
            fontsize=9,
        )

sst_colorbar = fig.colorbar(
    sst_shading, ax=axes[:, 0], orientation="horizontal", shrink=0.65, pad=0.02
)
sst_colorbar.set_label("Ocean SST anomaly (°C)")
sst_colorbar.set_ticks(np.arange(
    sst_anomaly_min_c,
    sst_anomaly_max_c + sst_anomaly_interval_c / 2,
    sst_anomaly_interval_c,
))
t2m_colorbar = fig.colorbar(
    t2m_shading, ax=axes[:, 1], orientation="horizontal", shrink=0.65, pad=0.02
)
t2m_colorbar.set_label("Land T2m anomaly (K)")
t2m_colorbar.set_ticks(np.arange(
    t2m_anomaly_min_c,
    t2m_anomaly_max_c + t2m_anomaly_interval_c / 2,
    t2m_anomaly_interval_c,
))
fig.suptitle(
    "Surface-temperature anomaly and Z500 anomaly (black contours)\n"
    "relative to focus-region HW onset days (>20% box-area coverage; lag -20 to +15 days)",
    fontsize=15,
)
fig.savefig(output_figure, dpi=dpi, bbox_inches="tight", facecolor="white")
plt.close(fig)

print("Sample sizes by lag:", sample_sizes, flush=True)
print("Saved:", output_file, flush=True)
print("Saved:", output_figure, flush=True)
