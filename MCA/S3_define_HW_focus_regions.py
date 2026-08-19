#!/usr/bin/env python3
"""Define lag-0 Mode 1 HW focus boxes and plot the two spatial loadings."""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import cartopy.crs as ccrs
import cartopy.feature as cfeature


# =============================================================================
# Parameters
# =============================================================================

input_file = "./MCA/MCA_NP_CONUS_lag00days.npz"
output_table = "./MCA/HW_focus_regions_lag00_mode1_thresholds0p4_0p5_0p6.csv"
output_figure = "./MCA/Figures/MCA_mode1_lag00days_HW_focus_box_variations.png"

thresholds = [0.4, 0.5, 0.6]
number_variations = 2
maximum_shift_degrees = 2
random_seed = 42
dpi = 300
cmap = "RdBu_r"
levels = np.linspace(-1, 1, 21)
box_linewidth = 2.5


data = np.load(input_file)
np_loading = data["np_patterns"][0]
conus_loading = data["conus_patterns"][0]

# This is the same separate-side normalization used in the existing MCA plots.
np_loading = np_loading / np.nanmax(np.abs(np_loading))
conus_loading = conus_loading / np.nanmax(np.abs(conus_loading))

rows = []
rng = np.random.default_rng(random_seed)

for region, loading, lat, lon, domain in [
    ("North Pacific", np_loading, data["np_lat"], data["np_lon"], [130, 235, 20, 65]),
    ("CONUS", conus_loading, data["conus_lat"], data["conus_lon"], [235, 290, 24, 50]),
]:
    for threshold in thresholds:
        selected = np.isfinite(loading) & (loading > threshold)
        y, x = np.where(selected)
        if len(y) == 0:
            raise ValueError(region + " has no grid cells above the threshold")

        lon_min_center = float(lon[x].min())
        lon_max_center = float(lon[x].max())
        lat_min_center = float(lat[y].min())
        lat_max_center = float(lat[y].max())
        lon_step = float(np.median(np.abs(np.diff(lon))))
        lat_step = float(np.median(np.abs(np.diff(lat))))
        base_box = [
            lon_min_center - lon_step / 2,
            lon_max_center + lon_step / 2,
            lat_min_center - lat_step / 2,
            lat_max_center + lat_step / 2,
        ]

        shifts = [(0, 0)]
        while len(shifts) <= number_variations:
            shift = tuple(rng.integers(
                -maximum_shift_degrees, maximum_shift_degrees + 1, size=2
            ))
            shifted_box = [
                base_box[0] + shift[0], base_box[1] + shift[0],
                base_box[2] + shift[1], base_box[3] + shift[1],
            ]
            inside_domain = (
                shifted_box[0] >= domain[0] and shifted_box[1] <= domain[1]
                and shifted_box[2] >= domain[2] and shifted_box[3] <= domain[3]
            )
            if shift != (0, 0) and shift not in shifts and inside_domain:
                shifts.append(shift)

        for variation, (lon_shift, lat_shift) in enumerate(shifts):
            rows.append({
                "region": region,
                "mode": 1,
                "lag_days": 0,
                "normalized_loading_threshold": threshold,
                "variation": variation,
                "random_seed": random_seed,
                "lon_shift_degrees": lon_shift,
                "lat_shift_degrees": lat_shift,
                "selected_grid_cells": int(selected.sum()),
                "selected_center_lon_min_degE": lon_min_center,
                "selected_center_lon_max_degE": lon_max_center,
                "selected_center_lat_min_degN": lat_min_center,
                "selected_center_lat_max_degN": lat_max_center,
                "box_west_degE": base_box[0] + lon_shift,
                "box_east_degE": base_box[1] + lon_shift,
                "box_south_degN": base_box[2] + lat_shift,
                "box_north_degN": base_box[3] + lat_shift,
            })

pd.DataFrame(rows).to_csv(output_table, index=False)


# =============================================================================
# Figure
# =============================================================================

fig, axes = plt.subplots(
    len(thresholds), 2, figsize=(14, 4.2 * len(thresholds)),
    subplot_kw={"projection": ccrs.PlateCarree(central_longitude=180)},
    constrained_layout=True,
)

contour = None
colors = ["forestgreen", "limegreen", "darkgreen"]
for row_index, threshold in enumerate(thresholds):
    for column, (region, loading, lat, lon, extent) in enumerate([
        ("North Pacific", np_loading, data["np_lat"], data["np_lon"], [130, 235, 20, 65]),
        ("CONUS", conus_loading, data["conus_lat"], data["conus_lon"], [235, 290, 24, 50]),
    ]):
        ax = axes[row_index, column]
        contour = ax.contourf(
            lon, lat, loading, levels=levels, cmap=cmap, extend="both",
            transform=ccrs.PlateCarree(),
        )
        ax.coastlines(linewidth=0.8)
        ax.add_feature(cfeature.BORDERS, linewidth=0.5)
        if region == "CONUS":
            ax.add_feature(cfeature.STATES, linewidth=0.35)
        ax.set_extent(extent, crs=ccrs.PlateCarree())
        gridlines = ax.gridlines(
            draw_labels=True, linewidth=0.3, color="gray", alpha=0.5,
            linestyle="--",
        )
        gridlines.top_labels = False
        gridlines.right_labels = False

        selected_rows = pd.DataFrame(rows)
        selected_rows = selected_rows[
            (selected_rows["region"] == region)
            & (selected_rows["normalized_loading_threshold"] == threshold)
        ]
        for _, box in selected_rows.iterrows():
            linestyle = "-" if box["variation"] == 0 else "--"
            label = "Base" if box["variation"] == 0 else "Variation " + str(int(box["variation"]))
            ax.add_patch(mpatches.Rectangle(
                (box["box_west_degE"], box["box_south_degN"]),
                box["box_east_degE"] - box["box_west_degE"],
                box["box_north_degN"] - box["box_south_degN"],
                fill=False, edgecolor=colors[int(box["variation"])],
                linestyle=linestyle, linewidth=box_linewidth,
                transform=ccrs.PlateCarree(), zorder=10, label=label,
            ))
        ax.set_title(region + " Mode 1, threshold > " + str(threshold))
        ax.legend(loc="lower left", frameon=True, fontsize=8)

colorbar = fig.colorbar(contour, ax=axes, orientation="horizontal", shrink=0.65, pad=0.08)
colorbar.set_label("Normalized MCA spatial loading")
fig.suptitle("Lag-0 Mode 1 HW focus regions and shifted variations", fontsize=14)
fig.savefig(output_figure, dpi=dpi, bbox_inches="tight", facecolor="white")
plt.close(fig)

print(pd.DataFrame(rows).to_string(index=False), flush=True)
print("Saved:", output_table, flush=True)
print("Saved:", output_figure, flush=True)
