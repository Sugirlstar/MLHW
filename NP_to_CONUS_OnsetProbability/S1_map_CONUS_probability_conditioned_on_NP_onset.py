#!/usr/bin/env python3
"""Map CONUS gridpoint LHW probability conditioned on NP focus-MHW onset.

Panel (a) is the probability that a grid cell experiences at least one LHW day
within days 0--7 after an eligible NP focus-MHW onset. Panel (b) is a
calendar-day-matched Monte Carlo baseline: for every onset, an 8-day window
starting on the same month/day is sampled from another year.
"""

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
import numpy as np
import pandas as pd


SAMPLE_FILE = Path(
    "./NP_to_CONUS_OnsetProbability/Inputs/"
    "focusHW_area20pct_sample_dates.csv"
)
CONUS_EVENT_FILE = Path(
    "./Detection/Outputs/"
    "LHW_CONUS_ERA5_T2m_events_JJA_1982_2021.npz"
)
ROOT = Path("./NP_to_CONUS_OnsetProbability")
OUTPUT_DIR = ROOT / "Outputs"
FIGURE_DIR = ROOT / "Figures"

START_YEAR = 1982
END_YEAR = 2021
WINDOW_START_DAY = 0
WINDOW_END_DAY = 7
MAP_EXTENT = [-125, -70, 24, 50]
PROBABILITY_LEVELS = np.arange(0, 34, 3)
CMAP = "YlOrRd"
DPI = 300
NUMBER_MATCHED_REPETITIONS = 1000
RANDOM_SEED = 42


OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

samples = pd.read_csv(SAMPLE_FILE)
samples["date"] = pd.to_datetime(samples["date"]).dt.normalize()
np_onsets_all = pd.DatetimeIndex(samples.loc[
    (samples["region"] == "North Pacific")
    & (samples["sample_type"] == "onset_only"),
    "date",
].drop_duplicates()).sort_values()

# Require the entire follow-up window to lie inside JJA.
last_complete_day = pd.to_datetime(
    np_onsets_all.year.astype(str) + "-08-31"
) - pd.Timedelta(days=WINDOW_END_DAY)
np_onsets = np_onsets_all[np_onsets_all <= last_complete_day]

with np.load(CONUS_EVENT_FILE) as events:
    event_dates = pd.DatetimeIndex(events["event_day_date"]).normalize()
    event_labels = events["binary_label"].astype(bool)
    lat = events["lat"].astype(np.float64)
    lon = events["lon"].astype(np.float64)
    region_mask = events["region_mask"].astype(bool)

# Reconstruct one union mask per JJA calendar day. Multiple tracked events may
# occur on the same date; a grid cell must never be counted twice on that date.
all_dates = pd.DatetimeIndex(np.concatenate([
    pd.date_range(f"{year}-06-01", f"{year}-08-31", freq="D").values
    for year in range(START_YEAR, END_YEAR + 1)
]))
date_to_index = {date: index for index, date in enumerate(all_dates)}
daily_lhw = np.zeros((len(all_dates), len(lat), len(lon)), dtype=bool)
for date in event_dates.unique():
    daily_lhw[date_to_index[date]] = np.any(event_labels[event_dates == date], axis=0)

# One binary map per NP onset: at least one LHW day in the inclusive 0--7-day
# window. Each onset therefore contributes exactly once at each grid cell.
conditional_samples = np.empty(
    (len(np_onsets), len(lat), len(lon)), dtype=bool
)
for index, onset in enumerate(np_onsets):
    window_indices = [
        date_to_index[onset + pd.Timedelta(days=lag)]
        for lag in range(WINDOW_START_DAY, WINDOW_END_DAY + 1)
    ]
    conditional_samples[index] = np.any(daily_lhw[window_indices], axis=0)
conditional_probability = conditional_samples.mean(axis=0) * 100.0

# Calendar-day-matched baseline. For each observed NP onset, candidate windows
# start on the same month/day in another year. Dates that are themselves an
# eligible NP onset are excluded so that the baseline is explicitly unconditioned
# on NP onset. Every Monte Carlo repetition contains exactly len(np_onsets)
# windows, matching panel (a)'s sample size and calendar-day distribution.
np_onset_set = set(np_onsets)
years = np.arange(START_YEAR, END_YEAR + 1)
window_map_cache = {}
matched_candidate_maps = []
matched_candidate_dates = []
for onset in np_onsets:
    candidates = [
        pd.Timestamp(year=year, month=onset.month, day=onset.day)
        for year in years
        if year != onset.year
    ]
    candidates = [date for date in candidates if date not in np_onset_set]
    if not candidates:
        raise RuntimeError(f"No matched non-onset dates available for {onset.date()}")
    for date in candidates:
        if date not in window_map_cache:
            window_indices = [
                date_to_index[date + pd.Timedelta(days=lag)]
                for lag in range(WINDOW_START_DAY, WINDOW_END_DAY + 1)
            ]
            window_map_cache[date] = np.any(daily_lhw[window_indices], axis=0)
    matched_candidate_dates.append(candidates)
    matched_candidate_maps.append(
        np.stack([window_map_cache[date] for date in candidates])
    )

rng = np.random.default_rng(RANDOM_SEED)
matched_baseline_replicates = np.empty(
    (NUMBER_MATCHED_REPETITIONS, len(lat), len(lon)), dtype=np.float32
)
for repetition in range(NUMBER_MATCHED_REPETITIONS):
    sampled_maps = [
        candidates[rng.integers(len(candidates))]
        for candidates in matched_candidate_maps
    ]
    matched_baseline_replicates[repetition] = (
        np.mean(sampled_maps, axis=0) * 100.0
    )

matched_baseline_probability = matched_baseline_replicates.mean(axis=0)
matched_baseline_lower = np.percentile(matched_baseline_replicates, 2.5, axis=0)
matched_baseline_upper = np.percentile(matched_baseline_replicates, 97.5, axis=0)
matched_upper_tail_p = (
    1 + np.sum(matched_baseline_replicates >= conditional_probability, axis=0)
) / (NUMBER_MATCHED_REPETITIONS + 1)

# Pointwise one-sided test: is the onset-conditioned probability larger than
# expected under the date-matched null distribution at this grid cell?
significant_increase = (
    (matched_upper_tail_p < 0.05)
    & (conditional_probability > matched_baseline_probability)
)

# Also save the conventional daily JJA climatological frequency for reuse.
daily_climatological_frequency = daily_lhw.mean(axis=0) * 100.0
probability_difference = conditional_probability - matched_baseline_probability

for field in [
    conditional_probability,
    matched_baseline_probability,
    matched_baseline_lower,
    matched_baseline_upper,
    matched_upper_tail_p,
    daily_climatological_frequency,
    probability_difference,
]:
    field[~region_mask] = np.nan
matched_baseline_replicates[:, ~region_mask] = np.nan

output_file = OUTPUT_DIR / "CONUS_gridpoint_LHW_probability_conditioned_on_NP_onset_0to7.npz"
np.savez_compressed(
    output_file,
    lon=lon,
    lat=lat,
    region_mask=region_mask.astype(np.uint8),
    conditional_probability_percent=conditional_probability,
    matched_baseline_probability_percent=matched_baseline_probability,
    matched_baseline_replicates_percent=matched_baseline_replicates,
    matched_baseline_2p5_percentile=matched_baseline_lower,
    matched_baseline_97p5_percentile=matched_baseline_upper,
    matched_upper_tail_p_value=matched_upper_tail_p,
    significant_increase_p_0p05=significant_increase.astype(np.uint8),
    daily_JJA_climatological_frequency_percent=daily_climatological_frequency,
    conditional_minus_matched_baseline_percentage_points=probability_difference,
    np_onset_dates=np_onsets.values.astype("datetime64[D]"),
    number_np_onsets=np.int32(len(np_onsets)),
    number_matched_windows_per_repetition=np.int32(len(np_onsets)),
    number_matched_repetitions=np.int32(NUMBER_MATCHED_REPETITIONS),
    random_seed=np.int64(RANDOM_SEED),
    window_start_day=np.int16(WINDOW_START_DAY),
    window_end_day=np.int16(WINDOW_END_DAY),
)

projection = ccrs.PlateCarree()
data_crs = ccrs.PlateCarree()
cmap = plt.get_cmap(CMAP)
norm = BoundaryNorm(PROBABILITY_LEVELS, cmap.N, clip=True)
fig, axes = plt.subplots(
    1, 2, figsize=(14.5, 5.0), constrained_layout=True,
    subplot_kw={"projection": projection},
)
fields = [conditional_probability, matched_baseline_probability]
titles = [
    f"(a) Conditional on NP focus-MHW onset (N={len(np_onsets)})\n"
    "CONUS LHW occurrence within days 0--7",
    f"(b) Date-matched baseline ({NUMBER_MATCHED_REPETITIONS} repetitions; "
    f"N={len(np_onsets)} each)\n"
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
    ax.add_feature(cfeature.STATES, linewidth=0.4, edgecolor="0.4")
    gridlines = ax.gridlines(
        draw_labels=True, linewidth=0.3, color="gray", alpha=0.5,
        linestyle=":",
    )
    gridlines.top_labels = False
    gridlines.right_labels = False
    ax.set_title(title, fontsize=12)
    if panel_index == 0:
        lon_grid, lat_grid = np.meshgrid(lon, lat)
        ax.scatter(
            lon_grid[significant_increase],
            lat_grid[significant_increase],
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
colorbar.set_label("Probability of at least one CONUS LHW day in an 8-day window (%)")
colorbar.set_ticks(PROBABILITY_LEVELS)

figure_file = FIGURE_DIR / "CONUS_gridpoint_LHW_probability_conditioned_on_NP_onset_0to7.png"
# The maintained publication figure is assembled jointly with the reciprocal
# NP map by S3_plot_combined_bidirectional_probability.py.
plt.close(fig)

print("Eligible NP onsets:", len(np_onsets), flush=True)
print("Matched repetitions:", NUMBER_MATCHED_REPETITIONS, flush=True)
print("Matched windows per repetition:", len(np_onsets), flush=True)
print("Significant CONUS grid cells (one-sided p < 0.05):",
      int(np.sum(significant_increase)), flush=True)
print("Conditional range over CONUS mask (%):",
      float(np.nanmin(conditional_probability)),
      float(np.nanmax(conditional_probability)), flush=True)
print("Matched-baseline mean range over CONUS mask (%):",
      float(np.nanmin(matched_baseline_probability)),
      float(np.nanmax(matched_baseline_probability)), flush=True)
print("Saved:", output_file, flush=True)
