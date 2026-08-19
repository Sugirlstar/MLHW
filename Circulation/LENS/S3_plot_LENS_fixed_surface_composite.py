#!/usr/bin/env python3

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter


# =============================================================================
# Parameters: plotting only; composites are not recalculated
# =============================================================================

variant = "lag-20to15_step05"
input_variant = "lag-10to10_step02" if variant == "lag-10to10_step02_diverging" else variant
data_root = "./Circulation/LENS/Outputs"
figure_dir = "./Circulation/LENS/Figures/fixed"
input_file = data_root + "/fixed/LENS_fixed_surfaceT_Z500_focusHW_onset_" + input_variant + ".npz"
land_mask_file = data_root + "/coupled/LENS_coupled_surfaceT_Z500_focusHW_onset_" + input_variant + ".npz"
figure_file = figure_dir + "/LENS_fixed_surfaceT_Z500_focusHW_onset_" + variant + ".png"
focus_box_file = "./MCA/HW_focus_regions_lag00_mode1_thresholds0p4_0p5_0p6.csv"

focus_threshold = 0.5
focus_variation = 0
map_extent = [130, 290, 20, 70]
temperature_ranges = {
    "lag-10to10_step02": (0, 2.4, 0.2, "RdPu"),
    "lag-10to10_step02_diverging": (-2.4, 2.4, 0.3, "PiYG_r"),
    "lag-20to15_step05": (0, 2.4, 0.2, "RdPu"),
    "lag-20to15_step05_diverging": (-2.4, 2.4, 0.3, "PiYG_r"),
}
trefht_min, trefht_max, trefht_interval, trefht_cmap = temperature_ranges[variant]
z500_limit = 50
z500_interval = 5
contour_linewidth = 1.1
contour_label_size = 9
coordinate_label_size = 10
panel_title_size = 11
column_title_size = 14
colorbar_label_size = 13
colorbar_tick_size = 11
dpi = 200


data = np.load(input_file)
mask_data = np.load(land_mask_file)
lags = data["lags"]
region = str(data["regions"][0])
sample_sizes = data["sample_sizes"][0]
lat = data["lat"]
lon = data["lon"]
trefht_composite = data["trefht_anomaly_composite_k"][0]
z500_composite = data["z500_anomaly_composite_m"][0]

# Fixed-SST has no SST field. The coupled SST valid-data mask is on the same
# 1-degree grid and is used only to keep ocean TREFHT grid cells blank.
coupled_sst = mask_data["sst_anomaly_composite_c"]
ocean_mask = np.any(np.isfinite(coupled_sst), axis=(0, 1))
land_trefht = np.where(ocean_mask[None, :, :], np.nan, trefht_composite)

boxes = pd.read_csv(focus_box_file)
boxes = boxes[
    (boxes["normalized_loading_threshold"] == focus_threshold)
    & (boxes["variation"] == focus_variation)
]
box = boxes[boxes["region"] == region].iloc[0]
trefht_levels = np.arange(
    trefht_min, trefht_max + trefht_interval / 2, trefht_interval
)
z500_levels = np.arange(-z500_limit, z500_limit + z500_interval, z500_interval)
z500_levels = z500_levels[z500_levels != 0]

fig = plt.figure(figsize=(7, 2.25 * len(lags) + 1.4), constrained_layout=True)
grid = fig.add_gridspec(
    len(lags) + 1, 1,
    height_ratios=[1] * len(lags) + [0.08], hspace=0.02,
)
axes = []

for lag_index, lag in enumerate(lags):
    ax = fig.add_subplot(
        grid[lag_index, 0],
        projection=ccrs.PlateCarree(central_longitude=180),
    )
    axes.append(ax)
    shading = ax.contourf(
        lon, lat, land_trefht[lag_index], levels=trefht_levels,
        cmap=trefht_cmap, extend="both", transform=ccrs.PlateCarree(),
    )
    contours = ax.contour(
        lon, lat, z500_composite[lag_index], levels=z500_levels,
        colors="black", linewidths=contour_linewidth,
        transform=ccrs.PlateCarree(),
    )
    ax.clabel(contours, fontsize=contour_label_size, inline=True, fmt="%d")
    ax.coastlines(color="0.35", linewidth=0.6)
    ax.add_feature(cfeature.BORDERS, edgecolor="0.45", linewidth=0.35)
    ax.add_feature(cfeature.STATES, edgecolor="0.55", linewidth=0.2)
    ax.set_extent(map_extent, crs=ccrs.PlateCarree())
    ax.set_yticks(np.arange(20, 71, 10), crs=ccrs.PlateCarree())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(axis="y", labelsize=coordinate_label_size)
    if lag_index == len(lags) - 1:
        ax.set_xticks(np.arange(130, 291, 60), crs=ccrs.PlateCarree())
        ax.xaxis.set_major_formatter(LongitudeFormatter())
        ax.tick_params(axis="x", labelsize=coordinate_label_size)
    ax.add_patch(mpatches.Rectangle(
        (box["box_west_degE"], box["box_south_degN"]),
        box["box_east_degE"] - box["box_west_degE"],
        box["box_north_degN"] - box["box_south_degN"],
        fill=False, edgecolor="limegreen", linewidth=1.3,
        transform=ccrs.PlateCarree(),
    ))
    ax.set_title("lag " + str(lag) + " days", fontsize=panel_title_size, pad=2)

axes[0].text(
    0.0, 1.17, region + " focus-HW onsets, N=" + str(sample_sizes[0]),
    transform=axes[0].transAxes, ha="left", va="bottom",
    fontsize=column_title_size,
)
colorbar_ax = fig.add_subplot(grid[-1, 0])
fig.colorbar(
    shading, cax=colorbar_ax, orientation="horizontal",
    label="Land TREFHT anomaly (K)",
)
colorbar_ax.tick_params(labelsize=colorbar_tick_size)
colorbar_ax.xaxis.label.set_size(colorbar_label_size)

fig.suptitle("LENS fixed-SST surface temperature and Z500 anomaly: " + variant)
os.makedirs(os.path.dirname(figure_file), exist_ok=True)
fig.savefig(figure_file, dpi=dpi, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("Read:", input_file, flush=True)
print("Land mask:", land_mask_file, flush=True)
print("Saved:", figure_file, flush=True)
