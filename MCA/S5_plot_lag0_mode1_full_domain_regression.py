#!/usr/bin/env python3
"""Plot full-domain SST and T2m regressions on lag-0 MCA Mode-1 coefficients.

Ocean SST anomaly is regressed on the standardized North-Pacific Mode-1
coefficient, while land T2m anomaly is regressed on the standardized CONUS
Mode-1 coefficient.  Unlike the regional MCA fields, both predictands come
from the complete 130--290 E, 20--70 N daily-anomaly domain.
"""

import os

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import xarray as xr
from cartopy.mpl.gridliner import LongitudeFormatter


# =============================================================================
# Settings
# =============================================================================

MCA_FILE = "./MCA/MCA_NP_CONUS_lag00days.npz"
SST_ANOMALY_FILE = (
    "./Detection/Outputs/"
    "OISST_SSTanomaly_daily_1982_2021_lon130E_70W_lat20N_70N_1dg.nc"
)
T2M_ANOMALY_FILE = (
    "./Detection/Outputs/"
    "ERA5_T2manomaly_daily_1982_2021_lon130E_70W_lat20N_70N_1dg.nc"
)
FOCUS_BOX_FILE = (
    "./MCA/"
    "HW_focus_regions_lag00_mode1_thresholds0p4_0p5_0p6.csv"
)
OUTPUT_FILE = (
    "./MCA/Figures/"
    "MCA_mode1_lag00_SST_T2m_regression_full_domain.png"
)

MODE_NUMBER = 1
FULL_EXTENT = [130, 290, 20, 70]
NP_MCA_DOMAIN = [130, 235, 20, 65]
CONUS_MCA_DOMAIN = [235, 290, 24, 50]

FIGSIZE = (14.5, 6.2)
DPI = 300
SST_CMAP = "coolwarm"
T2M_CMAP = "PiYG_r"
SST_REGRESSION_LEVELS = np.arange(-0.8, 0.801, 0.08)
T2M_REGRESSION_LEVELS = np.arange(-1.0, 1.001, 0.1)
SST_COLORBAR_TICKS = np.arange(-0.8, 0.801, 0.2)
T2M_COLORBAR_TICKS = np.arange(-1.0, 1.001, 0.2)
DOMAIN_BOX_LINEWIDTH = 1.6
FOCUS_THRESHOLD = 0.5
FOCUS_VARIATION = 0
FOCUS_BOX_COLOR = "limegreen"
FOCUS_BOX_LINEWIDTH = 1.8


def regress_field_on_standardized_coefficient(field, coefficient):
    """Return grid-point OLS slopes in K per one coefficient standard deviation."""
    predictor = np.asarray(coefficient, dtype=np.float64)
    predictor = (predictor - predictor.mean()) / predictor.std(ddof=1)

    # xarray keeps NaNs over land in SST while reducing only along time.
    predictor_da = xr.DataArray(
        predictor,
        dims=("time",),
        coords={"time": field.time},
    )
    valid_grid_cells = field.notnull().any("time")
    response = field - field.mean("time", skipna=True)
    slope = (response * predictor_da).sum("time", skipna=True) / (len(predictor) - 1)
    return slope.where(valid_grid_cells)


def add_domain_box(ax, extent):
    """Draw one of the two domains used to calculate the MCA."""
    west, east, south, north = extent
    ax.add_patch(mpatches.Rectangle(
        (west, south),
        east - west,
        north - south,
        fill=False,
        edgecolor="black",
        linestyle="--",
        linewidth=DOMAIN_BOX_LINEWIDTH,
        transform=ccrs.PlateCarree(),
        zorder=10,
    ))


os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
mode_index = MODE_NUMBER - 1

with np.load(MCA_FILE) as mca:
    np_coefficient = mca["np_expansion_coefficients"][:, mode_index]
    conus_coefficient = mca["conus_expansion_coefficients"][:, mode_index]
    regression_dates = mca["np_dates"].astype("datetime64[ns]")
    scf = float(mca["squared_covariance_fraction"][mode_index])
    correlation = float(mca["coefficient_correlation"][mode_index])

sst_dataset = xr.open_dataset(SST_ANOMALY_FILE)
t2m_dataset = xr.open_dataset(T2M_ANOMALY_FILE)
try:
    # ERA5 daily timestamps are 09:00 whereas OISST and MCA dates are 00:00.
    # Normalize all three to calendar days before selecting the paired samples.
    regression_dates = regression_dates.astype("datetime64[D]").astype("datetime64[ns]")
    sst = sst_dataset["SST_anomaly"].assign_coords(
        time=sst_dataset.time.values.astype("datetime64[D]").astype("datetime64[ns]")
    ).sel(time=regression_dates)
    t2m = t2m_dataset["T2m_anomaly"].assign_coords(
        time=t2m_dataset.time.values.astype("datetime64[D]").astype("datetime64[ns]")
    ).sel(time=regression_dates)

    if not np.array_equal(sst.time.values, t2m.time.values):
        raise ValueError("SST and T2m dates do not align")
    if len(sst.time) != len(np_coefficient):
        raise ValueError("Full-domain fields and MCA coefficients have different lengths")

    print("Regressing full-domain SST anomaly", flush=True)
    sst_regression = regress_field_on_standardized_coefficient(
        sst, np_coefficient
    ).load()
    print("Regressing full-domain T2m anomaly", flush=True)
    t2m_regression = regress_field_on_standardized_coefficient(
        t2m, conus_coefficient
    ).load()
finally:
    sst_dataset.close()
    t2m_dataset.close()

# OISST availability defines ocean. Plot ERA5 T2m only where OISST is absent,
# producing one continuous surface-temperature map without one field hiding the
# other. Grid coordinates are identical for the two full-domain products.
ocean_mask = np.isfinite(sst_regression)
sst_plot = sst_regression.where(ocean_mask)
t2m_plot = t2m_regression.where(~ocean_mask)

focus_boxes = pd.read_csv(FOCUS_BOX_FILE)
focus_boxes = focus_boxes[
    (focus_boxes["normalized_loading_threshold"] == FOCUS_THRESHOLD)
    & (focus_boxes["variation"] == FOCUS_VARIATION)
]

fig = plt.figure(figsize=FIGSIZE)
ax = plt.axes(projection=ccrs.PlateCarree(central_longitude=180))

sst_contour = ax.contourf(
    sst_plot.lon,
    sst_plot.lat,
    sst_plot,
    levels=SST_REGRESSION_LEVELS,
    cmap=SST_CMAP,
    extend="both",
    transform=ccrs.PlateCarree(),
)
t2m_contour = ax.contourf(
    t2m_plot.lon,
    t2m_plot.lat,
    t2m_plot,
    levels=T2M_REGRESSION_LEVELS,
    cmap=T2M_CMAP,
    extend="both",
    transform=ccrs.PlateCarree(),
)

ax.set_extent(FULL_EXTENT, crs=ccrs.PlateCarree())
ax.coastlines(linewidth=0.8, color="0.4")
ax.add_feature(cfeature.BORDERS, linewidth=0.5, edgecolor="0.5")
ax.add_feature(cfeature.STATES, linewidth=0.35, edgecolor="0.55")
gridlines = ax.gridlines(
    draw_labels=True,
    linewidth=0.3,
    color="gray",
    alpha=0.5,
    linestyle="--",
)
gridlines.top_labels = False
gridlines.right_labels = False
gridlines.xlocator = mticker.FixedLocator(
    [140, 160, 180, -160, -140, -120, -100, -80]
)
gridlines.xformatter = LongitudeFormatter()

add_domain_box(ax, NP_MCA_DOMAIN)
add_domain_box(ax, CONUS_MCA_DOMAIN)

for _, box in focus_boxes.iterrows():
    ax.add_patch(mpatches.Rectangle(
        (box["box_west_degE"], box["box_south_degN"]),
        box["box_east_degE"] - box["box_west_degE"],
        box["box_north_degN"] - box["box_south_degN"],
        fill=False,
        edgecolor=FOCUS_BOX_COLOR,
        linewidth=FOCUS_BOX_LINEWIDTH,
        transform=ccrs.PlateCarree(),
        zorder=11,
    ))

ax.set_title(
    "Lag-0 MCA Mode 1 full-domain homogeneous regression\n"
    "Ocean: SST on NP coefficient; land: T2m on CONUS coefficient   "
    + "SCF=" + format(scf, ".3f")
    + ", corr=" + format(correlation, ".3f"),
    fontsize=13,
)

fig.subplots_adjust(bottom=0.25)
sst_colorbar_ax = fig.add_axes([0.16, 0.09, 0.30, 0.035])
t2m_colorbar_ax = fig.add_axes([0.54, 0.09, 0.30, 0.035])

sst_colorbar = fig.colorbar(
    sst_contour,
    cax=sst_colorbar_ax,
    orientation="horizontal",
    ticks=SST_COLORBAR_TICKS,
)
sst_colorbar.set_label("Ocean SST regression (°C per 1 SD NP coefficient)")
t2m_colorbar = fig.colorbar(
    t2m_contour,
    cax=t2m_colorbar_ax,
    orientation="horizontal",
    ticks=T2M_COLORBAR_TICKS,
)
t2m_colorbar.set_label("Land T2m regression (K per 1 SD CONUS coefficient)")

fig.savefig(OUTPUT_FILE, dpi=DPI, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("Saved:", OUTPUT_FILE, flush=True)
