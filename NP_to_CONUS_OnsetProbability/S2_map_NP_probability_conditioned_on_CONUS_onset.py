#!/usr/bin/env python3
"""Map NP gridpoint MHW probability conditioned on CONUS focus-LHW onset."""

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.ticker import FixedLocator
import numpy as np
import pandas as pd


DATA_ROOT = Path("./Detection/Outputs")
SAMPLE_FILE = Path(
    "./NP_to_CONUS_OnsetProbability/Inputs/"
    "focusHW_area20pct_sample_dates.csv"
)
NP_EVENT_FILE = DATA_ROOT / "MHW_NorthPacific_OISST_events_JJA_1982_2021.npz"
ROOT = Path("./NP_to_CONUS_OnsetProbability")
OUTPUT_DIR = ROOT / "Outputs"
FIGURE_DIR = ROOT / "Figures"

START_YEAR = 1982
END_YEAR = 2021
WINDOW_START_DAY = 0
WINDOW_END_DAY = 7
MAP_EXTENT = [130, 235, 20, 65]
LONGITUDE_TICKS = np.array([140, 160, 180, -160, -140])
PROBABILITY_LEVELS = np.arange(0, 34, 3)
CMAP = "YlOrRd"
DPI = 300
NUMBER_MATCHED_REPETITIONS = 1000
RANDOM_SEED = 42


OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

samples = pd.read_csv(SAMPLE_FILE)
samples["date"] = pd.to_datetime(samples["date"]).dt.normalize()
conus_onsets_all = pd.DatetimeIndex(samples.loc[
    (samples["region"] == "CONUS")
    & (samples["sample_type"] == "onset_only"),
    "date",
].drop_duplicates()).sort_values()

# A complete follow-up window must remain inside the JJA-only event catalogue.
last_complete_day = pd.to_datetime(
    conus_onsets_all.year.astype(str) + "-08-31"
) - pd.Timedelta(days=WINDOW_END_DAY)
conus_onsets = conus_onsets_all[conus_onsets_all <= last_complete_day]

with np.load(NP_EVENT_FILE) as events:
    event_dates = pd.DatetimeIndex(events["event_day_date"]).normalize()
    event_labels = events["binary_label"].astype(bool)
    lat = events["lat"].astype(np.float64)
    lon = events["lon"].astype(np.float64)
    region_mask = events["region_mask"].astype(bool)

all_dates = pd.DatetimeIndex(np.concatenate([
    pd.date_range(f"{year}-06-01", f"{year}-08-31", freq="D").values
    for year in range(START_YEAR, END_YEAR + 1)
]))
date_to_index = {date: index for index, date in enumerate(all_dates)}
daily_mhw = np.zeros((len(all_dates), len(lat), len(lon)), dtype=bool)
for date in event_dates.unique():
    daily_mhw[date_to_index[date]] = np.any(
        event_labels[event_dates == date], axis=0
    )

# At each grid cell, each CONUS onset contributes one Boolean value indicating
# whether at least one NP MHW day occurs in the inclusive day-0--7 window.
conditional_samples = np.empty(
    (len(conus_onsets), len(lat), len(lon)), dtype=bool
)
for index, onset in enumerate(conus_onsets):
    indices = [
        date_to_index[onset + pd.Timedelta(days=lag)]
        for lag in range(WINDOW_START_DAY, WINDOW_END_DAY + 1)
    ]
    conditional_samples[index] = np.any(daily_mhw[indices], axis=0)
conditional_probability = conditional_samples.mean(axis=0) * 100.0

# Mirror the forward analysis: for each observed CONUS onset, sample an 8-day
# window beginning on the same month/day in another year. Eligible CONUS onset
# dates are excluded from the null candidates.
conus_onset_set = set(conus_onsets)
years = np.arange(START_YEAR, END_YEAR + 1)
window_map_cache = {}
matched_candidate_maps = []
for onset in conus_onsets:
    candidates = [
        pd.Timestamp(year=year, month=onset.month, day=onset.day)
        for year in years if year != onset.year
    ]
    candidates = [date for date in candidates if date not in conus_onset_set]
    if not candidates:
        raise RuntimeError(f"No matched non-onset dates for {onset.date()}")
    for date in candidates:
        if date not in window_map_cache:
            indices = [
                date_to_index[date + pd.Timedelta(days=lag)]
                for lag in range(WINDOW_START_DAY, WINDOW_END_DAY + 1)
            ]
            window_map_cache[date] = np.any(daily_mhw[indices], axis=0)
    matched_candidate_maps.append(
        np.stack([window_map_cache[date] for date in candidates])
    )

rng = np.random.default_rng(RANDOM_SEED)
matched_replicates = np.empty(
    (NUMBER_MATCHED_REPETITIONS, len(lat), len(lon)), dtype=np.float32
)
for repetition in range(NUMBER_MATCHED_REPETITIONS):
    sampled_maps = [
        candidate_maps[rng.integers(len(candidate_maps))]
        for candidate_maps in matched_candidate_maps
    ]
    matched_replicates[repetition] = np.mean(sampled_maps, axis=0) * 100.0

matched_probability = matched_replicates.mean(axis=0)
matched_lower = np.percentile(matched_replicates, 2.5, axis=0)
matched_upper = np.percentile(matched_replicates, 97.5, axis=0)
matched_upper_tail_p = (
    1 + np.sum(matched_replicates >= conditional_probability, axis=0)
) / (NUMBER_MATCHED_REPETITIONS + 1)
significant_increase = (
    (matched_upper_tail_p < 0.05)
    & (conditional_probability > matched_probability)
)

daily_climatology = daily_mhw.mean(axis=0) * 100.0
probability_difference = conditional_probability - matched_probability
for field in [
    conditional_probability, matched_probability, matched_lower, matched_upper,
    matched_upper_tail_p, daily_climatology, probability_difference,
]:
    field[~region_mask] = np.nan
matched_replicates[:, ~region_mask] = np.nan

output_file = (
    OUTPUT_DIR / "NP_gridpoint_MHW_probability_conditioned_on_CONUS_onset_0to7.npz"
)
np.savez_compressed(
    output_file,
    lon=lon,
    lat=lat,
    region_mask=region_mask.astype(np.uint8),
    conditional_probability_percent=conditional_probability,
    matched_baseline_probability_percent=matched_probability,
    matched_baseline_replicates_percent=matched_replicates,
    matched_baseline_2p5_percentile=matched_lower,
    matched_baseline_97p5_percentile=matched_upper,
    matched_upper_tail_p_value=matched_upper_tail_p,
    significant_increase_p_0p05=significant_increase.astype(np.uint8),
    daily_JJA_climatological_frequency_percent=daily_climatology,
    conditional_minus_matched_baseline_percentage_points=probability_difference,
    conus_onset_dates=conus_onsets.values.astype("datetime64[D]"),
    number_conus_onsets=np.int32(len(conus_onsets)),
    number_all_conus_onsets=np.int32(len(conus_onsets_all)),
    number_matched_windows_per_repetition=np.int32(len(conus_onsets)),
    number_matched_repetitions=np.int32(NUMBER_MATCHED_REPETITIONS),
    random_seed=np.int64(RANDOM_SEED),
    window_start_day=np.int16(WINDOW_START_DAY),
    window_end_day=np.int16(WINDOW_END_DAY),
)

projection = ccrs.PlateCarree(central_longitude=180)
data_crs = ccrs.PlateCarree()
cmap = plt.get_cmap(CMAP)
norm = BoundaryNorm(PROBABILITY_LEVELS, cmap.N, clip=True)
fig, axes = plt.subplots(
    1, 2, figsize=(14.5, 5.0), constrained_layout=True,
    subplot_kw={"projection": projection},
)
fields = [conditional_probability, matched_probability]
titles = [
    f"(a) Conditional on CONUS focus-LHW onset (N={len(conus_onsets)})\n"
    "North Pacific MHW occurrence within days 0--7",
    f"(b) Date-matched baseline ({NUMBER_MATCHED_REPETITIONS} repetitions; "
    f"N={len(conus_onsets)} each)\n"
    "Same-month/day 8-day windows sampled from other years",
]
mesh = None
for panel_index, (ax, field, title) in enumerate(zip(axes, fields, titles)):
    mesh = ax.pcolormesh(
        lon, lat, field, transform=data_crs, cmap=cmap, norm=norm,
        shading="nearest", rasterized=True,
    )
    ax.set_extent(MAP_EXTENT, crs=data_crs)
    ax.coastlines(linewidth=0.75, color="0.25")
    ax.add_feature(cfeature.BORDERS, linewidth=0.5, edgecolor="0.35")
    gridlines = ax.gridlines(
        draw_labels=True, linewidth=0.3, color="gray", alpha=0.5,
        linestyle=":",
    )
    # Gridliner longitudes use the conventional -180..180 representation,
    # even though the source grid and map extent are expressed as 0..360.
    gridlines.xlocator = FixedLocator(LONGITUDE_TICKS)
    gridlines.top_labels = False
    gridlines.right_labels = False
    ax.set_title(title, fontsize=12)
    if panel_index == 0:
        lon_grid, lat_grid = np.meshgrid(lon, lat)
        ax.scatter(
            lon_grid[significant_increase], lat_grid[significant_increase],
            transform=data_crs, s=7, c="black", marker="x", linewidths=0.6,
            zorder=5,
        )
        ax.text(
            0.01, 0.01, "Black crosses: one-sided p < 0.05",
            transform=ax.transAxes, fontsize=8, ha="left", va="bottom",
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
            zorder=6,
        )

colorbar = fig.colorbar(
    mesh, ax=axes, orientation="horizontal", pad=0.08, fraction=0.07,
    aspect=45, extend="max",
)
colorbar.set_label(
    "Probability of at least one North Pacific MHW day in an 8-day window (%)"
)
colorbar.set_ticks(PROBABILITY_LEVELS)

figure_file = (
    FIGURE_DIR / "NP_gridpoint_MHW_probability_conditioned_on_CONUS_onset_0to7.png"
)
# The maintained publication figure is assembled jointly with the reciprocal
# CONUS map by S3_plot_combined_bidirectional_probability.py.
plt.close(fig)

print("All/eligible CONUS onsets:", len(conus_onsets_all), len(conus_onsets), flush=True)
print("Significant NP grid cells:", int(np.sum(significant_increase)), flush=True)
print("Conditional range (%):", float(np.nanmin(conditional_probability)),
      float(np.nanmax(conditional_probability)), flush=True)
print("Matched-baseline range (%):", float(np.nanmin(matched_probability)),
      float(np.nanmax(matched_probability)), flush=True)
print("Saved:", output_file, flush=True)
