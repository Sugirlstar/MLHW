#!/usr/bin/env python3

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


# Parameters
data_dir = "./Circulation/LENS/Outputs/Hovmoller"
figure_dir = "./Circulation/LENS/Figures/Hovmoller"
sample_type = "onset_only"
sample_tag = "focusHW20pct_" + sample_type
latitude_variants = [
    ("40N", "40N"),
]
file_suffix = "_TREFHT_SST_Z500_" + sample_tag + "_lag-20to20.npz"
trefht_cmap = "PiYG_r"
sst_cmap = "coolwarm"
number_shading_levels = 30
z500_levels = np.arange(-50, 51, 5)
z500_levels = z500_levels[z500_levels != 0]
z500_linewidth = 1.8
contour_label_size = 14
axis_label_size = 20
tick_label_size = 17
panel_title_size = 21
figure_title_size = 23
colorbar_label_size = 19
colorbar_tick_size = 16
dpi = 200


def longitude_label(value, position):
    if value == 180:
        return "180°"
    if value < 180:
        return str(int(value)) + "°E"
    return str(int(360 - value)) + "°W"


os.makedirs(figure_dir, exist_ok=True)

for latitude_name, latitude_title in latitude_variants:
    coupled_file = data_dir + "/LENS_coupled_Hovmoller_" + latitude_name + file_suffix
    fixed_file = data_dir + "/LENS_fixed_Hovmoller_" + latitude_name + file_suffix
    coupled = np.load(coupled_file)
    fixed = np.load(fixed_file)

    lon = coupled["lon"]
    lags = coupled["lags"]
    coupled_n = int(coupled["number_focus_LHW_days"])
    fixed_n = int(fixed["number_focus_LHW_days"])

    fig = plt.figure(figsize=(17, 12), constrained_layout=True)
    grid = fig.add_gridspec(
        2, 3, width_ratios=[1, 0.025, 0.025], hspace=0.06, wspace=0.08
    )
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0])]

    coupled_trefht = axes[0].contourf(
        lon, lags, coupled["trefht_anomaly_composite_k"],
        levels=number_shading_levels, cmap=trefht_cmap, extend="both",
    )
    coupled_sst = axes[0].contourf(
        lon, lags, coupled["sst_anomaly_composite_c"],
        levels=number_shading_levels, cmap=sst_cmap, extend="both",
    )
    coupled_z500 = axes[0].contour(
        lon, lags, coupled["z500_anomaly_composite_m"],
        levels=z500_levels, colors="black", linewidths=z500_linewidth,
    )
    axes[0].clabel(
        coupled_z500, inline=True, fontsize=contour_label_size, fmt="%d"
    )

    fixed_trefht = axes[1].contourf(
        lon, lags, fixed["trefht_anomaly_composite_k"],
        levels=number_shading_levels, cmap=trefht_cmap, extend="both",
    )
    fixed_z500 = axes[1].contour(
        lon, lags, fixed["z500_anomaly_composite_m"],
        levels=z500_levels, colors="black", linewidths=z500_linewidth,
    )
    axes[1].clabel(
        fixed_z500, inline=True, fontsize=contour_label_size, fmt="%d"
    )

    axes[0].set_title(
        "(a) Fully-coupled CESM, N=" + str(coupled_n),
        fontsize=panel_title_size, loc="left",
    )
    axes[1].set_title(
        "(b) Fixed-SST CESM, N=" + str(fixed_n),
        fontsize=panel_title_size, loc="left",
    )
    for ax in axes:
        ax.set_xlim(
            142 if latitude_name == "40N" else lon.min(),
            285 if latitude_name == "40N" else lon.max(),
        )
        ax.set_ylim(lags.min(), lags.max())
        ax.set_ylabel("Time lag (days)", fontsize=axis_label_size)
        ax.tick_params(axis="both", labelsize=tick_label_size, width=1.4, length=7)
        ax.xaxis.set_major_formatter(FuncFormatter(longitude_label))
        ax.axhline(0, color="gray", linewidth=1.5, linestyle="--", zorder=10)
        if latitude_name == "40N":
            ax.set_xticks([160, 180, 200, 220, 240, 260, 280])
    axes[0].tick_params(axis="x", labelbottom=(latitude_name == "40N"))
    axes[1].set_xlabel("Longitude", fontsize=axis_label_size)

    coupled_sst_cax = fig.add_subplot(grid[0, 1])
    coupled_trefht_cax = fig.add_subplot(grid[0, 2])
    fixed_blank_cax = fig.add_subplot(grid[1, 1])
    fixed_blank_cax.axis("off")
    fixed_trefht_cax = fig.add_subplot(grid[1, 2])

    coupled_sst_colorbar = fig.colorbar(coupled_sst, cax=coupled_sst_cax)
    coupled_trefht_colorbar = fig.colorbar(coupled_trefht, cax=coupled_trefht_cax)
    fixed_trefht_colorbar = fig.colorbar(fixed_trefht, cax=fixed_trefht_cax)
    coupled_sst_colorbar.set_label("SST anomaly (°C)", fontsize=colorbar_label_size)
    coupled_trefht_colorbar.set_label("TREFHT anomaly (K)", fontsize=colorbar_label_size)
    fixed_trefht_colorbar.set_label("TREFHT anomaly (K)", fontsize=colorbar_label_size)
    for colorbar in [coupled_sst_colorbar, coupled_trefht_colorbar, fixed_trefht_colorbar]:
        colorbar.ax.tick_params(labelsize=colorbar_tick_size)

    fig.suptitle(
        "Hovmöller composites relative to >20% CONUS focus-region LHW "
        + ("onset days, " if sample_type == "onset_only" else "days, ")
        + latitude_title,
        fontsize=figure_title_size,
    )
    figure_file = (
        figure_dir + "/LENS_paired_Hovmoller_" + latitude_name
        + "_TREFHT_SST_Z500_" + sample_tag + "_lag-20to20.png"
    )
    fig.savefig(figure_file, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Read:", coupled_file, flush=True)
    print("Read:", fixed_file, flush=True)
    print("Saved:", figure_file, flush=True)
