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
# Parameters: change plotting settings here; composites are not recalculated
# =============================================================================

data_dir = "./Circulation/LENS/Outputs/coupled"
figure_dir = "./Circulation/LENS/Figures/coupled"
focus_box_file = "./MCA/HW_focus_regions_lag00_mode1_thresholds0p4_0p5_0p6.csv"

variants = [
    "lag-20to15_step05",
]
diverging_variants = [False]
input_variants = {}
selected_variant = "all"

# [NP SST, NP TREFHT, CONUS SST, CONUS TREFHT]
colorbar_ranges = {
    "lag-10to10_step02": [(0, 1.0, 0.1), (0, 0.8, 0.05), (0, 0.4, 0.05), (0, 2.2, 0.2)],
    "lag-10to10_step02_diverging": [(-0.4, 0.8, 0.1), (-1, 1, 0.1), (-0.3, 0.3, 0.05), (-1.6, 2.2, 0.2)],
    "lag-20to15_step05": [(0, 1.0, 0.1), (0, 0.8, 0.05), (0, 0.4, 0.05), (0, 2.2, 0.2)],
    "lag-20to15_step05_diverging": [(-0.4, 0.8, 0.1), (-1, 1, 0.1), (-0.3, 0.3, 0.05), (-1.6, 2.2, 0.2)],
}

focus_threshold = 0.5
focus_variation = 0
map_extent = [130, 290, 20, 70]
z500_limit = 50
z500_interval = 5
dpi = 200
colorbar_label_size = 13
colorbar_tick_size = 11
coordinate_label_size = 10
panel_title_size = 11
column_title_size = 14
contour_linewidth = 1.1
contour_label_size = 9


os.makedirs(figure_dir, exist_ok=True)
boxes = pd.read_csv(focus_box_file)
boxes = boxes[
    (boxes["normalized_loading_threshold"] == focus_threshold)
    & (boxes["variation"] == focus_variation)
]
z500_levels = np.arange(-z500_limit, z500_limit + z500_interval, z500_interval)
z500_levels = z500_levels[z500_levels != 0]

plot_settings = list(zip(variants, diverging_variants))
if selected_variant != "all":
    plot_settings = [item for item in plot_settings if item[0] == selected_variant]

for variant, diverging in plot_settings:
    input_variant = input_variants.get(variant, variant)
    input_file = data_dir + "/LENS_coupled_surfaceT_Z500_focusHW_onset_" + input_variant + ".npz"
    data = np.load(input_file)
    lags = data["lags"]
    regions = data["regions"]
    lat = data["lat"]
    lon = data["lon"]
    sample_sizes = data["sample_sizes"]
    sst_composite = data["sst_anomaly_composite_c"]
    trefht_composite = data["trefht_anomaly_composite_k"]
    z500_composite = data["z500_anomaly_composite_m"]

    ranges = colorbar_ranges[variant]
    sst_levels_by_region = [
        np.arange(ranges[0][0], ranges[0][1] + ranges[0][2] / 2, ranges[0][2]),
        np.arange(ranges[2][0], ranges[2][1] + ranges[2][2] / 2, ranges[2][2]),
    ]
    trefht_levels_by_region = [
        np.arange(ranges[1][0], ranges[1][1] + ranges[1][2] / 2, ranges[1][2]),
        np.arange(ranges[3][0], ranges[3][1] + ranges[3][2] / 2, ranges[3][2]),
    ]

    fig = plt.figure(figsize=(14, 2.25 * len(lags) + 2.5), constrained_layout=True)
    grid = fig.add_gridspec(
        len(lags) + 2, len(regions),
        height_ratios=[1] * len(lags) + [0.08, 0.08],
        hspace=0.02, wspace=0.03,
    )
    axes = np.empty((len(lags), len(regions)), dtype=object)
    sst_colorbars = [None] * len(regions)
    trefht_colorbars = [None] * len(regions)

    for lag_index, lag in enumerate(lags):
        for region_index, region in enumerate(regions):
            ax = fig.add_subplot(
                grid[lag_index, region_index],
                projection=ccrs.PlateCarree(central_longitude=180),
            )
            axes[lag_index, region_index] = ax
            sst_field = sst_composite[region_index, lag_index]
            land_trefht = np.where(
                np.isfinite(sst_field), np.nan,
                trefht_composite[region_index, lag_index],
            )
            if diverging:
                sst_cmap, trefht_cmap = "coolwarm", "PiYG_r"
            else:
                sst_cmap, trefht_cmap = "YlOrRd", "RdPu"

            sst_shading = ax.contourf(
                lon, lat, sst_field,
                levels=sst_levels_by_region[region_index], cmap=sst_cmap,
                extend="both", transform=ccrs.PlateCarree(),
            )
            trefht_shading = ax.contourf(
                lon, lat, land_trefht,
                levels=trefht_levels_by_region[region_index], cmap=trefht_cmap,
                extend="both", transform=ccrs.PlateCarree(),
            )
            contours = ax.contour(
                lon, lat, z500_composite[region_index, lag_index],
                levels=z500_levels, colors="black", linewidths=contour_linewidth,
                transform=ccrs.PlateCarree(),
            )
            ax.clabel(contours, fontsize=contour_label_size, inline=True, fmt="%d")
            ax.coastlines(color="0.35", linewidth=0.6)
            ax.add_feature(cfeature.BORDERS, edgecolor="0.45", linewidth=0.35)
            ax.add_feature(cfeature.STATES, edgecolor="0.55", linewidth=0.2)
            ax.set_extent(map_extent, crs=ccrs.PlateCarree())
            if region_index == 0:
                ax.set_yticks(np.arange(20, 71, 10), crs=ccrs.PlateCarree())
                ax.yaxis.set_major_formatter(LatitudeFormatter())
                ax.tick_params(axis="y", labelsize=coordinate_label_size)
            if lag_index == len(lags) - 1:
                ax.set_xticks(np.arange(130, 291, 60), crs=ccrs.PlateCarree())
                ax.xaxis.set_major_formatter(LongitudeFormatter())
                ax.tick_params(axis="x", labelsize=coordinate_label_size)
            box = boxes[boxes["region"] == region].iloc[0]
            ax.add_patch(mpatches.Rectangle(
                (box["box_west_degE"], box["box_south_degN"]),
                box["box_east_degE"] - box["box_west_degE"],
                box["box_north_degN"] - box["box_south_degN"],
                fill=False, edgecolor="limegreen", linewidth=1.3,
                transform=ccrs.PlateCarree(),
            ))
            ax.set_title("lag " + str(lag) + " days", fontsize=panel_title_size, pad=2)
            sst_colorbars[region_index] = sst_shading
            trefht_colorbars[region_index] = trefht_shading

    for region_index, region in enumerate(regions):
        sst_cax = fig.add_subplot(grid[-2, region_index])
        trefht_cax = fig.add_subplot(grid[-1, region_index])
        fig.colorbar(
            sst_colorbars[region_index], cax=sst_cax, orientation="horizontal",
            label=str(region) + " Ocean SST anomaly (degC)",
        )
        fig.colorbar(
            trefht_colorbars[region_index], cax=trefht_cax, orientation="horizontal",
            label=str(region) + " land TREFHT anomaly (K)",
        )
        sst_cax.tick_params(labelsize=colorbar_tick_size)
        trefht_cax.tick_params(labelsize=colorbar_tick_size)
        sst_cax.xaxis.label.set_size(colorbar_label_size)
        trefht_cax.xaxis.label.set_size(colorbar_label_size)

    for region_index, region in enumerate(regions):
        axes[0, region_index].text(
            0.0, 1.17,
            str(region) + " focus-HW onsets, N=" + str(sample_sizes[region_index, 0]),
            transform=axes[0, region_index].transAxes,
            ha="left", va="bottom", fontsize=column_title_size,
        )

    fig.suptitle("LENS coupled surface temperature and Z500 anomaly: " + variant)
    figure_file = figure_dir + "/LENS_coupled_surfaceT_Z500_focusHW_onset_" + variant + ".png"
    fig.savefig(figure_file, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Read:", input_file, flush=True)
    print("Saved:", figure_file, flush=True)
