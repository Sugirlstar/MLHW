#!/usr/bin/env python3
"""Plot lagged MCA spatial patterns and lag-dependent statistics."""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature


# =============================================================================
# Parameters: edit this block when plotting settings change
# =============================================================================

input_dir = "./MCA"
output_dir = "./MCA/Figures"
lags = np.arange(0, 41, 2)
number_modes = 5
dpi = 200
cmap = "RdBu_r"

os.makedirs(output_dir, exist_ok=True)


# =============================================================================
# Figure 1: five paired spatial patterns for every lag
# =============================================================================

levels = np.linspace(-1, 1, 21)

for lag in lags:
    input_file = input_dir + "/MCA_NP_CONUS_lag" + str(lag).zfill(2) + "days.npz"
    data = np.load(input_file)

    np_patterns = data["np_patterns"]
    conus_patterns = data["conus_patterns"]
    scf = data["squared_covariance_fraction"]
    correlation = data["coefficient_correlation"]

    fig, axes = plt.subplots(
        number_modes,
        2,
        figsize=(13, 3.0 * number_modes),
        subplot_kw={"projection": ccrs.PlateCarree(central_longitude=180)},
        constrained_layout=True,
    )

    contour = None
    for mode in range(number_modes):
        np_pattern = np_patterns[mode]
        conus_pattern = conus_patterns[mode]

        # Singular-vector amplitude depends on normalization. Normalize each
        # side separately here to compare spatial structure on [-1, 1].
        np_pattern = np_pattern / np.nanmax(np.abs(np_pattern))
        conus_pattern = conus_pattern / np.nanmax(np.abs(conus_pattern))

        ax = axes[mode, 0]
        contour = ax.contourf(
            data["np_lon"], data["np_lat"], np_pattern,
            levels=levels, cmap=cmap, extend="both",
            transform=ccrs.PlateCarree(),
        )
        ax.coastlines(linewidth=0.7)
        ax.set_extent([130, 235, 20, 65], crs=ccrs.PlateCarree())
        gridlines = ax.gridlines(
            draw_labels=True, linewidth=0.3, color="gray", alpha=0.5,
            linestyle="--",
        )
        gridlines.top_labels = False
        gridlines.right_labels = False
        ax.set_title(
            "Mode " + str(mode + 1) + " North Pacific"
            + "   SCF=" + format(scf[mode], ".3f"),
            fontsize=10,
        )

        ax = axes[mode, 1]
        contour = ax.contourf(
            data["conus_lon"], data["conus_lat"], conus_pattern,
            levels=levels, cmap=cmap, extend="both",
            transform=ccrs.PlateCarree(),
        )
        ax.coastlines(linewidth=0.7)
        ax.add_feature(cfeature.BORDERS, linewidth=0.5)
        ax.add_feature(cfeature.STATES, linewidth=0.35)
        ax.set_extent([235, 290, 24, 50], crs=ccrs.PlateCarree())
        gridlines = ax.gridlines(
            draw_labels=True, linewidth=0.3, color="gray", alpha=0.5,
            linestyle="--",
        )
        gridlines.top_labels = False
        gridlines.right_labels = False
        ax.set_title(
            "Mode " + str(mode + 1) + " CONUS"
            + "   r=" + format(correlation[mode], ".3f"),
            fontsize=10,
        )

    colorbar = fig.colorbar(
        contour, ax=axes, orientation="horizontal", shrink=0.55, pad=0.02
    )
    colorbar.set_label("Normalized MCA spatial loading")
    fig.suptitle(
        "Lagged MCA: North Pacific at day t, CONUS at day t+"
        + str(lag) + " days",
        fontsize=14,
    )

    output_file = output_dir + "/MCA_patterns_lag" + str(lag).zfill(2) + "days.png"
    fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", output_file, flush=True)


# =============================================================================
# Figure 2: SCF and expansion-coefficient correlation versus lag
# =============================================================================

summary = pd.read_csv(input_dir + "/MCA_NP_CONUS_summary_lag00_40_interval02.csv")
colors = plt.cm.viridis(np.linspace(0.05, 0.95, number_modes))

fig, axes = plt.subplots(2, 1, figsize=(8, 8), sharex=True, constrained_layout=True)

for mode in range(1, number_modes + 1):
    selected = summary[summary["mode"] == mode]
    axes[0].plot(
        selected["lag_days"], selected["squared_covariance_fraction"],
        marker="o", linewidth=1.8, color=colors[mode - 1],
        label="Mode " + str(mode),
    )
    axes[1].plot(
        selected["lag_days"], selected["coefficient_correlation"],
        marker="o", linewidth=1.8, color=colors[mode - 1],
        label="Mode " + str(mode),
    )

axes[0].set_ylabel("Squared covariance fraction")
axes[0].set_title("MCA covariance by lag")
axes[0].grid(alpha=0.3)
axes[0].legend(ncol=3, frameon=False)

axes[1].set_xlabel("CONUS lag relative to North Pacific (days)")
axes[1].set_ylabel("Expansion-coefficient correlation")
axes[1].set_xticks(lags)
axes[1].grid(alpha=0.3)

output_file = output_dir + "/MCA_SCF_correlation_by_lag.png"
fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
plt.close(fig)
print("Saved:", output_file, flush=True)
