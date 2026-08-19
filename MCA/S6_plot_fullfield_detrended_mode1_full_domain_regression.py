#!/usr/bin/env python3
"""Plot full-domain regressions for detrended full-field SST--T2m MCA Mode 1.

This figure-only step uses the previously calculated detrended full-field MCA
coefficients. It independently reproduces the same pre-climatology linear
detrending over the complete data domain, then regresses ocean SST and land
T2m anomalies on their corresponding standardized Mode-1 coefficients.
"""

import os
import warnings

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LongitudeFormatter
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import xarray as xr


# =============================================================================
# Settings
# =============================================================================

DATA_DIR = "./Data_preprocess/Outputs"
MCA_FILE = (
    DATA_DIR + "/Explore/JJA_PreDetection_Detrended_HW_MCA/FullField_MCA/"
    "MCA_fullfield_preDetection_detrended_JJA_lag00.npz"
)
SST_FILE = DATA_DIR + "/OISST_SST_mean_1981_2024_lon130E_70W_lat20N_70N_1dg.nc"
T2M_FILE = DATA_DIR + "/ERA5_T2m_daily_1deg_lon130E_70W_lat20N_70N_1979_2024.nc"
OUTPUT_FILE = (
    "./MCA/Figures/"
    "MCA_fullfield_detrended_SST_T2m_mode1_two_panel.png"
)

START_YEAR, END_YEAR = 1982, 2021
MONTHS = [6, 7, 8]
DAYS_PER_YEAR = 92
MODE_NUMBER = 1
FULL_EXTENT = [130, 290, 20, 70]
NP_MCA_DOMAIN = [130, 235, 20, 65]
CONUS_MCA_DOMAIN = [235, 290, 24, 50]

FIGSIZE = (14.5, 6.2)
DPI = 300
SST_CMAP = "coolwarm"
T2M_CMAP = "PiYG_r"
SST_REGRESSION_LEVELS = np.arange(-0.8, 0.801, 0.08)
T2M_REGRESSION_LEVELS = np.arange(-2.5, 2.501, 0.25)
SST_COLORBAR_TICKS = np.arange(-0.8, 0.801, 0.2)
T2M_COLORBAR_TICKS = np.arange(-2.5, 2.501, 0.5)
DOMAIN_BOX_LINEWIDTH = 1.6


def read_full_jja(input_file, variable, dates):
    """Read the complete-domain JJA field on the requested date axis."""
    dataset = xr.open_dataset(input_file)
    if "time" not in dataset.coords and "valid_time" in dataset.coords:
        dataset = dataset.rename({"valid_time": "time"})
    field = dataset[variable]
    keep = (
        field.time.dt.month.isin(MONTHS)
        & (field.time.dt.year >= START_YEAR)
        & (field.time.dt.year <= END_YEAR)
    )
    field = field.where(keep, drop=True).transpose("time", "lat", "lon").load()
    dataset.close()
    actual_dates = pd.DatetimeIndex(field.time.values).normalize()
    if not np.array_equal(actual_dates.values, dates.values):
        raise ValueError(input_file + " does not match the complete JJA date axis")
    return field.lat.values, field.lon.values, field.values.astype(np.float32)


def detrended_calendar_anomaly(values, dates):
    """Detrend raw daily temperature first, then remove calendar-day means."""
    time = dates.year.to_numpy(dtype=np.float64)
    time += (dates.dayofyear.to_numpy(dtype=np.float64) - 1.0) / 365.25
    time -= time.mean()

    flat = values.reshape(len(dates), -1).astype(np.float64)
    valid = np.isfinite(flat)
    count = valid.sum(axis=0)
    mean = np.divide(
        np.nansum(flat, axis=0),
        count,
        out=np.full(flat.shape[1], np.nan),
        where=count > 0,
    )
    numerator = np.nansum(time[:, None] * (flat - mean[None, :]), axis=0)
    denominator = np.sum(time[:, None] ** 2 * valid, axis=0)
    slope = np.divide(
        numerator,
        denominator,
        out=np.zeros(flat.shape[1]),
        where=denominator > 0,
    )
    flat -= time[:, None] * slope[None, :]
    detrended = flat.reshape(values.shape)
    by_year = detrended.reshape(
        END_YEAR - START_YEAR + 1,
        DAYS_PER_YEAR,
        *values.shape[1:],
    )
    # OISST is intentionally all-NaN over land.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        calendar_mean = np.nanmean(by_year, axis=0)
    return (by_year - calendar_mean[None]).reshape(values.shape).astype(np.float32)


def regress_field_on_standardized_coefficient(field, coefficient):
    """Return homogeneous OLS slopes and preserve the source validity mask."""
    predictor = np.asarray(coefficient, dtype=np.float64)
    predictor = (predictor - predictor.mean()) / predictor.std(ddof=1)
    valid_grid_cells = np.any(np.isfinite(field), axis=0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        centered = field - np.nanmean(field, axis=0, keepdims=True)
    centered = np.where(np.isfinite(centered), centered, 0.0)
    slope = np.tensordot(predictor, centered, axes=(0, 0)) / (len(predictor) - 1)
    slope[~valid_grid_cells] = np.nan
    return slope.astype(np.float32)


def add_domain_box(ax, extent):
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
    dates = pd.DatetimeIndex(mca["dates"]).normalize()
    np_coefficient = mca["np_expansion_coefficients"][:, mode_index]
    conus_coefficient = mca["conus_expansion_coefficients"][:, mode_index]
    scf = float(mca["squared_covariance_fraction"][mode_index])
    correlation = float(mca["coefficient_correlation"][mode_index])

print("Reading and detrending full-domain SST", flush=True)
lat, lon, raw_sst = read_full_jja(SST_FILE, "sst", dates)
sst_anomaly = detrended_calendar_anomaly(raw_sst, dates)
del raw_sst
sst_regression = regress_field_on_standardized_coefficient(
    sst_anomaly, np_coefficient
)
del sst_anomaly

print("Reading and detrending full-domain T2m", flush=True)
t2m_lat, t2m_lon, raw_t2m = read_full_jja(T2M_FILE, "t2m", dates)
if not np.array_equal(lat, t2m_lat) or not np.array_equal(lon, t2m_lon):
    raise ValueError("Full-domain SST and T2m grids do not align")
t2m_anomaly = detrended_calendar_anomaly(raw_t2m, dates)
del raw_t2m
t2m_regression = regress_field_on_standardized_coefficient(
    t2m_anomaly, conus_coefficient
)
del t2m_anomaly

ocean_mask = np.isfinite(sst_regression)
sst_plot = np.where(ocean_mask, sst_regression, np.nan)
t2m_plot = np.where(~ocean_mask, t2m_regression, np.nan)

fig = plt.figure(figsize=FIGSIZE)
ax = plt.axes(projection=ccrs.PlateCarree(central_longitude=180))
sst_contour = ax.contourf(
    lon,
    lat,
    sst_plot,
    levels=SST_REGRESSION_LEVELS,
    cmap=SST_CMAP,
    extend="both",
    transform=ccrs.PlateCarree(),
)
t2m_contour = ax.contourf(
    lon,
    lat,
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
ax.set_title(
    "Lag-0 detrended full-field MCA Mode 1 homogeneous regression\n"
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
