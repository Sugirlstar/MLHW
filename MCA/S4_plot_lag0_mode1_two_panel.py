#!/usr/bin/env python3
"""Make compact two-panel lag-0 MCA Mode-1 loading and regression maps.

The regression maps are homogeneous regressions: the North Pacific event-only
SST-anomaly field is regressed on its own standardized Mode-1 expansion
coefficient, and the CONUS event-only T2m-anomaly field is regressed on its own
standardized Mode-1 expansion coefficient. Regression values therefore have
units of K per one standard deviation of the corresponding coefficient.
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import pandas as pd


# =============================================================================
# QUICK-TUNE SETTINGS
# Most appearance changes, especially color bars, should only require edits here.
# =============================================================================

MCA_FILE = "./MCA/MCA_NP_CONUS_lag00days.npz"
FIELD_FILE = "./MCA/HW_Tanom_fields_JJA_1982_2021.npz"
FOCUS_BOX_FILE = (
    "./MCA/"
    "HW_focus_regions_lag00_mode1_thresholds0p4_0p5_0p6.csv"
)
OUTPUT_DIR = "./MCA/Figures"

MODE_NUMBER = 1
FIGSIZE = (14.0, 5.2)
DPI = 300
CMAP = "RdBu_r"

# Normalized MCA-loading figure: one shared dimensionless color bar.
LOADING_LEVELS = np.linspace(-1.0, 1.0, 21)
LOADING_COLORBAR_TICKS = np.arange(-1.0, 1.01, 0.2)
LOADING_COLORBAR_LABEL = "Normalized MCA spatial loading"

# Regression figure: separate color ranges are useful because SST and T2m
# amplitudes differ. Set the two arrays equal if a common visual scale is wanted.
SST_REGRESSION_LEVELS = np.arange(-0.8, 0.801, 0.08)
T2M_REGRESSION_LEVELS = np.arange(-1.0, 1.001, 0.1)
SST_COLORBAR_TICKS = np.arange(-0.8, 0.801, 0.2)
T2M_COLORBAR_TICKS = np.arange(-1.0, 1.001, 0.2)
SST_REGRESSION_COLORBAR_LABEL = "Regression coefficient (°C per 1 SD)"
T2M_REGRESSION_COLORBAR_LABEL = "Regression coefficient (K per 1 SD)"

# Color-bar geometry. These parameters are intentionally exposed for quick edits.
COLORBAR_ORIENTATION = "horizontal"
COLORBAR_PAD = 0.09
COLORBAR_FRACTION = 0.075
COLORBAR_ASPECT = 35

NP_EXTENT = [130, 235, 20, 65]
CONUS_EXTENT = [235, 290, 24, 50]
COASTLINE_WIDTH = 0.7
BORDER_WIDTH = 0.5
STATE_WIDTH = 0.35
GRIDLINE_WIDTH = 0.3
FOCUS_THRESHOLD = 0.5
FOCUS_VARIATION = 0
FOCUS_BOX_COLOR = "limegreen"
FOCUS_BOX_LINEWIDTH = 2.0

LOADING_OUTPUT = OUTPUT_DIR + "/MCA_mode1_lag00_two_panel.png"
REGRESSION_OUTPUT = OUTPUT_DIR + "/MCA_mode1_lag00_SST_T2m_regression.png"


# =============================================================================
# Helpers
# =============================================================================

def add_map_features(ax, extent, add_states=False):
    """Apply common map extent and geographic decoration."""
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.coastlines(linewidth=COASTLINE_WIDTH)
    ax.add_feature(cfeature.BORDERS, linewidth=BORDER_WIDTH)
    if add_states:
        ax.add_feature(cfeature.STATES, linewidth=STATE_WIDTH)
    gridlines = ax.gridlines(
        draw_labels=True,
        linewidth=GRIDLINE_WIDTH,
        color="gray",
        alpha=0.5,
        linestyle="--",
    )
    gridlines.top_labels = False
    gridlines.right_labels = False


def regress_field_on_standardized_coefficient(field, coefficient):
    """Return grid-point OLS slopes for a predictor standardized to unit SD."""
    predictor = np.asarray(coefficient, dtype=np.float64)
    predictor = (predictor - predictor.mean()) / predictor.std(ddof=1)
    response = np.asarray(field, dtype=np.float64)
    response = response - response.mean(axis=0, keepdims=True)

    # With a centered unit-sample-SD predictor, this is the OLS slope at every
    # grid cell. Its units are K per one standard deviation of the coefficient.
    return np.tensordot(predictor, response, axes=(0, 0)) / (len(predictor) - 1)


def make_axes():
    """Create the same two-panel layout for both output figures."""
    fig, axes = plt.subplots(
        1,
        2,
        figsize=FIGSIZE,
        subplot_kw={"projection": ccrs.PlateCarree(central_longitude=180)},
        constrained_layout=True,
    )
    return fig, axes


# =============================================================================
# Read the saved MCA and event-only fields
# =============================================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)
mode_index = MODE_NUMBER - 1

with np.load(MCA_FILE) as mca:
    np_lat = mca["np_lat"]
    np_lon = mca["np_lon"]
    conus_lat = mca["conus_lat"]
    conus_lon = mca["conus_lon"]
    np_mask = mca["np_mask"].astype(bool)
    conus_mask = mca["conus_mask"].astype(bool)
    np_pattern = mca["np_patterns"][mode_index].astype(np.float64)
    conus_pattern = mca["conus_patterns"][mode_index].astype(np.float64)
    np_coefficient = mca["np_expansion_coefficients"][:, mode_index]
    conus_coefficient = mca["conus_expansion_coefficients"][:, mode_index]
    scf = float(mca["squared_covariance_fraction"][mode_index])
    correlation = float(mca["coefficient_correlation"][mode_index])

focus_boxes = pd.read_csv(FOCUS_BOX_FILE)
focus_boxes = focus_boxes[
    (focus_boxes["normalized_loading_threshold"] == FOCUS_THRESHOLD)
    & (focus_boxes["variation"] == FOCUS_VARIATION)
].set_index("region")


# =============================================================================
# Figure 1: normalized Mode-1 MCA loadings
# =============================================================================

np_loading = np_pattern / np.nanmax(np.abs(np_pattern))
conus_loading = conus_pattern / np.nanmax(np.abs(conus_pattern))

fig, axes = make_axes()
loading_maps = []
for ax, lon, lat, loading, extent, title, states in [
    (
        axes[0], np_lon, np_lat, np_loading, NP_EXTENT,
        "North Pacific SST   SCF=" + format(scf, ".3f"), False,
    ),
    (
        axes[1], conus_lon, conus_lat, conus_loading, CONUS_EXTENT,
        "CONUS T2m   corr=" + format(correlation, ".3f"), True,
    ),
]:
    loading_maps.append(ax.contourf(
        lon,
        lat,
        loading,
        levels=LOADING_LEVELS,
        cmap=CMAP,
        extend="both",
        transform=ccrs.PlateCarree(),
    ))
    add_map_features(ax, extent, add_states=states)
    ax.set_title(title, fontsize=13)

colorbar = fig.colorbar(
    loading_maps[-1],
    ax=axes,
    orientation=COLORBAR_ORIENTATION,
    pad=COLORBAR_PAD,
    fraction=COLORBAR_FRACTION,
    aspect=COLORBAR_ASPECT,
    ticks=LOADING_COLORBAR_TICKS,
)
colorbar.set_label(LOADING_COLORBAR_LABEL)
fig.savefig(LOADING_OUTPUT, dpi=DPI, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("Saved:", LOADING_OUTPUT, flush=True)


# =============================================================================
# Figure 2: fields regressed on their corresponding Mode-1 coefficients
# =============================================================================

with np.load(FIELD_FILE) as fields:
    np_field = fields["np_tanom"]
    conus_field = fields["conus_tanom"]

np_regression = regress_field_on_standardized_coefficient(
    np_field, np_coefficient
)
conus_regression = regress_field_on_standardized_coefficient(
    conus_field, conus_coefficient
)
np_regression[~np_mask] = np.nan
conus_regression[~conus_mask] = np.nan

fig, axes = make_axes()
regression_maps = []
for ax, lon, lat, regression, levels, extent, title, states in [
    (
        axes[0], np_lon, np_lat, np_regression, SST_REGRESSION_LEVELS,
        NP_EXTENT, "North Pacific SST   SCF=" + format(scf, ".3f"), False,
    ),
    (
        axes[1], conus_lon, conus_lat, conus_regression, T2M_REGRESSION_LEVELS,
        CONUS_EXTENT, "CONUS T2m   corr=" + format(correlation, ".3f"), True,
    ),
]:
    regression_maps.append(ax.contourf(
        lon,
        lat,
        regression,
        levels=levels,
        cmap=CMAP,
        extend="both",
        transform=ccrs.PlateCarree(),
    ))
    add_map_features(ax, extent, add_states=states)
    ax.set_title(title, fontsize=13)

# Overlay the active Mode-1, threshold-0.5, unshifted focus boxes used by the
# downstream heatwave analyses.
for ax, region in zip(axes, ["North Pacific", "CONUS"]):
    box = focus_boxes.loc[region]
    ax.add_patch(mpatches.Rectangle(
        (box["box_west_degE"], box["box_south_degN"]),
        box["box_east_degE"] - box["box_west_degE"],
        box["box_north_degN"] - box["box_south_degN"],
        fill=False,
        edgecolor=FOCUS_BOX_COLOR,
        linewidth=FOCUS_BOX_LINEWIDTH,
        transform=ccrs.PlateCarree(),
        zorder=10,
    ))

# Each panel has its own color bar because SST and T2m generally require
# different ranges. Edit the *_REGRESSION_LEVELS arrays above to fine-tune them.
for ax, contour, ticks, label in zip(
    axes,
    regression_maps,
    [SST_COLORBAR_TICKS, T2M_COLORBAR_TICKS],
    [SST_REGRESSION_COLORBAR_LABEL, T2M_REGRESSION_COLORBAR_LABEL],
):
    colorbar = fig.colorbar(
        contour,
        ax=ax,
        orientation=COLORBAR_ORIENTATION,
        pad=COLORBAR_PAD,
        fraction=COLORBAR_FRACTION,
        aspect=COLORBAR_ASPECT,
        ticks=ticks,
    )
    colorbar.set_label(label)

fig.savefig(REGRESSION_OUTPUT, dpi=DPI, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("Saved:", REGRESSION_OUTPUT, flush=True)
