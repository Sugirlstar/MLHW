#!/usr/bin/env python3
"""Combine the bidirectional 0--7-day probability maps into one 2x2 figure."""

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LongitudeFormatter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.ticker import FixedLocator
import numpy as np


ROOT = Path("./NP_to_CONUS_OnsetProbability")
OUTPUT_DIR = ROOT / "Outputs"
FIGURE_DIR = ROOT / "Figures"
NP_FILE = OUTPUT_DIR / "NP_gridpoint_MHW_probability_conditioned_on_CONUS_onset_0to7.npz"
CONUS_FILE = OUTPUT_DIR / "CONUS_gridpoint_LHW_probability_conditioned_on_NP_onset_0to7.npz"
FIGURE_FILE = FIGURE_DIR / "NP_CONUS_gridpoint_HW_probability_conditioned_on_remote_onset_0to7.png"

PROBABILITY_LEVELS = np.arange(0, 34, 3)
CMAP = "YlOrRd"
DPI = 300


with np.load(NP_FILE) as source:
    np_data = {name: source[name] for name in source.files}
with np.load(CONUS_FILE) as source:
    conus_data = {name: source[name] for name in source.files}

columns = [
    {
        "name": "North Pacific MHW",
        "condition": "conditioned on CONUS focus-LHW onset",
        "data": np_data,
        "extent": [130, 235, 20, 65],
        "longitude_ticks": [140, 160, 180, -160, -140],
        "number_onsets": int(np_data["number_conus_onsets"]),
    },
    {
        "name": "CONUS LHW",
        "condition": "conditioned on NP focus-MHW onset",
        "data": conus_data,
        "extent": [-125, -70, 26, 50],
        "longitude_ticks": [-120, -110, -100, -90, -80, -70],
        "number_onsets": int(conus_data["number_np_onsets"]),
    },
]

projection = ccrs.PlateCarree(central_longitude=180)
data_crs = ccrs.PlateCarree()
cmap = plt.get_cmap(CMAP)
norm = BoundaryNorm(PROBABILITY_LEVELS, cmap.N, clip=True)

fig, axes = plt.subplots(
    2,
    2,
    figsize=(13.2, 7.6),
    subplot_kw={"projection": projection},
    constrained_layout=False,
)
fig.subplots_adjust(
    left=0.055,
    right=0.89,
    bottom=0.075,
    top=0.88,
    wspace=0.13,
    hspace=0.18,
)

mesh = None
for column_index, column in enumerate(columns):
    data = column["data"]
    fields = [
        data["conditional_probability_percent"],
        data["matched_baseline_probability_percent"],
    ]
    for row_index, field in enumerate(fields):
        ax = axes[row_index, column_index]
        mesh = ax.pcolormesh(
            data["lon"],
            data["lat"],
            field,
            transform=data_crs,
            cmap=cmap,
            norm=norm,
            shading="nearest",
            rasterized=True,
        )
        ax.set_extent(column["extent"], crs=data_crs)
        ax.coastlines(linewidth=0.75, color="0.4")
        ax.add_feature(cfeature.BORDERS, linewidth=0.5, edgecolor="0.5")
        if column_index == 1:
            ax.add_feature(cfeature.STATES, linewidth=0.4, edgecolor="0.55")
        gridlines = ax.gridlines(
            draw_labels=True,
            linewidth=0.3,
            color="gray",
            alpha=0.5,
            linestyle=":",
        )
        gridlines.xlocator = FixedLocator(column["longitude_ticks"])
        gridlines.xformatter = LongitudeFormatter()
        gridlines.top_labels = False
        gridlines.right_labels = False

        if row_index == 0:
            ax.set_title(
                column["name"] + "\n" + column["condition"]
                + " (N=" + str(column["number_onsets"]) + ")",
                fontsize=12,
            )
            significant = data["significant_increase_p_0p05"].astype(bool)
            lon_grid, lat_grid = np.meshgrid(data["lon"], data["lat"])
            ax.scatter(
                lon_grid[significant],
                lat_grid[significant],
                transform=data_crs,
                s=6,
                c="black",
                marker="x",
                linewidths=0.55,
                zorder=5,
            )
        else:
            repetitions = int(data["number_matched_repetitions"])
            ax.set_title(
                "Date-matched baseline (" + str(repetitions) + " repetitions)",
                fontsize=11,
            )

# A dedicated short axis keeps the shared color bar from spanning both rows.
colorbar_ax = fig.add_axes([0.915, 0.23, 0.018, 0.50])
colorbar = fig.colorbar(
    mesh,
    cax=colorbar_ax,
    orientation="vertical",
    extend="max",
    ticks=PROBABILITY_LEVELS,
)
colorbar.set_label("Probability of at least one HW day within days 0--7 (%)")

fig.suptitle(
    "Bidirectional gridpoint HW probability within days 0--7 after remote-region onset",
    fontsize=15,
)
fig.savefig(FIGURE_FILE, dpi=DPI, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("Saved:", FIGURE_FILE, flush=True)
