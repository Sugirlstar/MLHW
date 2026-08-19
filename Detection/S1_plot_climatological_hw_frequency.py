#!/usr/bin/env python3
"""Plot climatological JJA HW occurrence frequency for NP and CONUS."""

import os
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import BoundaryNorm


# =============================================================================
# Parameters: edit this block when plotting settings change
# =============================================================================

input_dir = "./Detection/Outputs"
output_dir = "./Detection/Figures"

number_years = 40
days_per_season = 92
total_jja_days = number_years * days_per_season

color_levels = np.arange(0, 8.5, 0.5)
color_map = "YlOrRd"
dpi = 300


# =============================================================================
# Functions used once for North Pacific and once for CONUS
# =============================================================================

def calculate_frequency(input_file, total_days):
    """Calculate percentage of JJA days covered by a retained HW."""

    data = np.load(input_file)
    dates = data["event_day_date"]
    labels = data["binary_label"].astype(bool)
    lat = data["lat"]
    lon = data["lon"]
    region_mask = data["region_mask"].astype(bool)

    counts = np.zeros(labels.shape[1:], dtype=np.int32)

    # Several separate events can occur on the same date. Take their union so
    # one grid cell on one date is never counted more than once.
    for date in np.unique(dates):
        counts += np.any(labels[dates == date], axis=0)

    frequency = 100 * counts / total_days
    frequency = np.ma.masked_where(~region_mask, frequency)
    return lon, lat, frequency


def plot_frequency(lon, lat, frequency, extent, title, output_file, add_states):
    """Plot one occurrence-frequency map."""

    if extent[0] > 0:
        projection = ccrs.PlateCarree(central_longitude=180)
    else:
        projection = ccrs.PlateCarree()

    data_crs = ccrs.PlateCarree()
    cmap = plt.get_cmap(color_map)
    norm = BoundaryNorm(color_levels, cmap.N, clip=True)

    fig = plt.figure(figsize=(10.5, 5.4))
    ax = fig.add_subplot(1, 1, 1, projection=projection)
    mesh = ax.pcolormesh(
        lon,
        lat,
        frequency,
        transform=data_crs,
        cmap=cmap,
        norm=norm,
        shading="nearest",
        rasterized=True,
    )

    ax.set_extent(extent, crs=data_crs)
    ax.coastlines(linewidth=0.75)
    ax.add_feature(cfeature.BORDERS, linewidth=0.55)
    if add_states:
        ax.add_feature(cfeature.STATES, linewidth=0.45)

    gridlines = ax.gridlines(
        draw_labels=True,
        linewidth=0.35,
        color="gray",
        alpha=0.55,
        linestyle=":",
    )
    gridlines.top_labels = False
    gridlines.right_labels = False
    ax.set_title(title, fontsize=15, pad=10)

    colorbar = fig.colorbar(
        mesh,
        ax=ax,
        orientation="horizontal",
        pad=0.10,
        fraction=0.07,
        aspect=35,
        extend="max",
    )
    colorbar.set_label("Occurrence frequency (% of JJA days)", fontsize=12)
    colorbar.set_ticks(np.arange(0, 9, 1))

    fig.savefig(output_file, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", output_file, flush=True)


# =============================================================================
# Calculate and plot North Pacific and CONUS frequency
# =============================================================================

os.makedirs(output_dir, exist_ok=True)

regions = [
    {
        "input_file": input_dir + "/MHW_NorthPacific_OISST_events_JJA_1982_2021.npz",
        "extent": (130, 235, 20, 65),
        "title": (
            "Climatological Marine Heatwave Occurrence Frequency\n"
            "North Pacific OISST, JJA 1982–2021"
        ),
        "output_file": (
            output_dir + "/climatological_MHW_occurrence_frequency_NorthPacific.png"
        ),
        "add_states": False,
    },
    {
        "input_file": input_dir + "/LHW_CONUS_ERA5_T2m_events_JJA_1982_2021.npz",
        "extent": (-125, -70, 24, 49),
        "title": (
            "Climatological Land Heatwave Occurrence Frequency\n"
            "CONUS ERA5 T2m, JJA 1982–2021"
        ),
        "output_file": (
            output_dir + "/climatological_LHW_occurrence_frequency_CONUS.png"
        ),
        "add_states": True,
    },
]

for region in regions:
    lon, lat, frequency = calculate_frequency(region["input_file"], total_jja_days)
    plot_frequency(
        lon, lat, frequency, region["extent"], region["title"],
        region["output_file"], region["add_states"],
    )
