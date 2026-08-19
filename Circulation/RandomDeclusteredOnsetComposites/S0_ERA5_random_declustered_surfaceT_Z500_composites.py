#!/usr/bin/env python3
"""ERA5/OISST composites from random maximum 20-day-spaced onset samples."""

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr


ROOT = Path("./Circulation/RandomDeclusteredOnsetComposites")
FIGURE_DIR = ROOT / "Figures"
OUTPUT_DIR = ROOT / "Outputs"
SAMPLE_FILE = Path(
    "./NP_to_CONUS_OnsetProbability/Inputs/"
    "focusHW_area20pct_sample_dates.csv"
)
SST_FILE = Path(
    "./Detection/Outputs/"
    "OISST_SSTanomaly_daily_1982_2021_lon130E_70W_lat20N_70N_1dg.nc"
)
T2M_FILE = Path(
    "./Detection/Outputs/"
    "ERA5_T2manomaly_daily_1982_2021_lon130E_70W_lat20N_70N_1dg.nc"
)
Z500_FILE = Path(
    "./Circulation/"
    "ERA5_Z500anomaly_subtractseasonal_daily_1deg_lon130E_70W_lat20N_70N_1979_2021.nc"
)
FOCUS_BOX_FILE = Path(
    "./MCA/"
    "HW_focus_regions_lag00_mode1_thresholds0p4_0p5_0p6.csv"
)

REGIONS = ["North Pacific", "CONUS"]
LAGS = np.arange(-20, 16, 5)
MINIMUM_ONSET_SPACING_DAYS = 20
NUMBER_SELECTION_REPETITIONS = 200
NUMBER_YEAR_BOOTSTRAPS = 1000
RANDOM_SEED = 42
BOOTSTRAP_SEED = 314159
SST_LIMIT = 2.0
T2M_LIMIT = 3.0
Z500_LIMIT = 50
Z500_INTERVAL = 5
DPI = 250


def random_maximum_spaced_subset(dates, minimum_spacing, rng):
    """Uniformly sample an optimal-cardinality spaced subset, year by year."""
    selected_all = []
    years = pd.DatetimeIndex(dates).year
    for year in np.unique(years):
        year_dates = np.sort(dates[years == year].values.astype("datetime64[D]"))
        values = year_dates.astype(np.int64)
        n = len(values)
        next_index = np.searchsorted(values, values + minimum_spacing, side="left")

        best = np.zeros(n + 1, dtype=np.int16)
        ways = [0] * (n + 1)
        ways[n] = 1
        for index in range(n - 1, -1, -1):
            take = 1 + int(best[next_index[index]])
            skip = int(best[index + 1])
            best[index] = max(take, skip)
            count = 0
            if take == best[index]:
                count += ways[next_index[index]]
            if skip == best[index]:
                count += ways[index + 1]
            ways[index] = count

        chosen = []
        index = 0
        while index < n:
            take = 1 + int(best[next_index[index]])
            skip = int(best[index + 1])
            if take > skip:
                choose_take = True
            elif skip > take:
                choose_take = False
            else:
                take_ways = ways[next_index[index]]
                skip_ways = ways[index + 1]
                choose_take = rng.random() < take_ways / (take_ways + skip_ways)
            if choose_take:
                chosen.append(year_dates[index])
                index = int(next_index[index])
            else:
                index += 1
        selected_all.extend(chosen)
    return np.sort(np.asarray(selected_all, dtype="datetime64[D]"))


def build_random_samples(onsets, repetitions, rng):
    samples = [
        random_maximum_spaced_subset(onsets, MINIMUM_ONSET_SPACING_DAYS, rng)
        for _ in range(repetitions)
    ]
    sizes = {len(sample) for sample in samples}
    if len(sizes) != 1:
        raise RuntimeError(f"Maximum sample size changed across repetitions: {sizes}")
    return np.stack(samples)


def selection_weights(onsets, samples):
    lookup = {date: index for index, date in enumerate(onsets.values.astype("datetime64[D]"))}
    counts = np.zeros(len(onsets), dtype=np.int32)
    for sample in samples:
        for date in sample:
            counts[lookup[date]] += 1
    return counts / len(samples)


def load_needed_dates(path, variable, needed_dates):
    """Open each anomaly file once and load all required dates in one read."""
    ds = xr.open_dataset(path)
    available = ds.time.values.astype("datetime64[D]")
    date_to_source_index = {date: index for index, date in enumerate(available)}
    missing = [date for date in needed_dates if date not in date_to_source_index]
    if missing:
        raise KeyError(f"{path} is missing {len(missing)} required dates")
    source_indices = [date_to_source_index[date] for date in needed_dates]
    values = ds[variable].isel(time=source_indices).load().values.astype(np.float32)
    lat = ds.lat.values
    lon = ds.lon.values
    ds.close()
    return values, lat, lon, {date: index for index, date in enumerate(needed_dates)}


def weighted_composite_and_year_bootstrap(
    values, date_lookup, onsets, weights, bootstrap_year_counts
):
    years = np.arange(1982, 2022)
    onset_year = onsets.year.values
    composite = np.empty((len(LAGS), *values.shape[1:]), dtype=np.float32)
    lower = np.empty_like(composite)
    upper = np.empty_like(composite)
    significant = np.zeros_like(composite, dtype=bool)

    for lag_index, lag in enumerate(LAGS):
        shifted = (onsets + pd.to_timedelta(int(lag), unit="D")).values.astype("datetime64[D]")
        indices = np.array([date_lookup[date] for date in shifted])
        field = values[indices]
        finite = np.isfinite(field)
        weighted_values = np.where(finite, field, 0.0) * weights[:, None, None]
        weighted_valid = finite * weights[:, None, None]

        annual_numerator = np.zeros((len(years), *field.shape[1:]), dtype=np.float32)
        annual_denominator = np.zeros_like(annual_numerator)
        for year_index, year in enumerate(years):
            selected = onset_year == year
            annual_numerator[year_index] = weighted_values[selected].sum(axis=0)
            annual_denominator[year_index] = weighted_valid[selected].sum(axis=0)

        numerator = annual_numerator.sum(axis=0)
        denominator = annual_denominator.sum(axis=0)
        composite[lag_index] = np.divide(
            numerator, denominator,
            out=np.full_like(numerator, np.nan), where=denominator > 0,
        )

        bootstrap_numerator = np.tensordot(
            bootstrap_year_counts, annual_numerator, axes=(1, 0)
        )
        bootstrap_denominator = np.tensordot(
            bootstrap_year_counts, annual_denominator, axes=(1, 0)
        )
        bootstrap_composites = np.divide(
            bootstrap_numerator, bootstrap_denominator,
            out=np.full_like(bootstrap_numerator, np.nan),
            where=bootstrap_denominator > 0,
        )
        lower[lag_index] = np.nanpercentile(bootstrap_composites, 2.5, axis=0)
        upper[lag_index] = np.nanpercentile(bootstrap_composites, 97.5, axis=0)
        significant[lag_index] = (
            (lower[lag_index] > 0) | (upper[lag_index] < 0)
        )
    return composite, lower, upper, significant


FIGURE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

samples = pd.read_csv(SAMPLE_FILE)
samples["date"] = pd.to_datetime(samples["date"])
onsets = {
    region: pd.DatetimeIndex(samples.loc[
        (samples["region"] == region) & (samples["sample_type"] == "onset_only"),
        "date",
    ].drop_duplicates()).sort_values()
    for region in REGIONS
}

rng = np.random.default_rng(RANDOM_SEED)
random_samples = {
    region: build_random_samples(onsets[region], NUMBER_SELECTION_REPETITIONS, rng)
    for region in REGIONS
}
weights = {
    region: selection_weights(onsets[region], random_samples[region])
    for region in REGIONS
}

all_shifted_dates = []
for region in REGIONS:
    for lag in LAGS:
        all_shifted_dates.extend(
            (onsets[region] + pd.to_timedelta(int(lag), unit="D")).values.astype("datetime64[D]")
        )
needed_dates = np.unique(np.asarray(all_shifted_dates, dtype="datetime64[D]"))

print(f"Loading {len(needed_dates)} unique dates once from each anomaly file", flush=True)
sst_values, sst_lat, sst_lon, sst_lookup = load_needed_dates(
    SST_FILE, "SST_anomaly", needed_dates
)
t2m_values, t2m_lat, t2m_lon, t2m_lookup = load_needed_dates(
    T2M_FILE, "T2m_anomaly", needed_dates
)
z500_values, z500_lat, z500_lon, z500_lookup = load_needed_dates(
    Z500_FILE, "z", needed_dates
)

bootstrap_rng = np.random.default_rng(BOOTSTRAP_SEED)
bootstrap_year_indices = bootstrap_rng.integers(
    0, 40, size=(NUMBER_YEAR_BOOTSTRAPS, 40)
)
bootstrap_year_counts = np.zeros((NUMBER_YEAR_BOOTSTRAPS, 40), dtype=np.int16)
for index, sampled_years in enumerate(bootstrap_year_indices):
    bootstrap_year_counts[index] = np.bincount(sampled_years, minlength=40)

results = {}
for region in REGIONS:
    results[region] = {}
    for name, values, lookup in [
        ("sst", sst_values, sst_lookup),
        ("t2m", t2m_values, t2m_lookup),
        ("z500", z500_values, z500_lookup),
    ]:
        results[region][name] = weighted_composite_and_year_bootstrap(
            values, lookup, onsets[region], weights[region], bootstrap_year_counts
        )

output_file = OUTPUT_DIR / "ERA5_OISST_random_maximum_20day_spaced_composites.npz"
output_payload = {
    "lags": LAGS,
    "selection_repetitions": np.int32(NUMBER_SELECTION_REPETITIONS),
    "year_bootstrap_repetitions": np.int32(NUMBER_YEAR_BOOTSTRAPS),
    "minimum_onset_spacing_days": np.int16(MINIMUM_ONSET_SPACING_DAYS),
    "random_seed": np.int64(RANDOM_SEED),
    "bootstrap_seed": np.int64(BOOTSTRAP_SEED),
    "sst_lat": sst_lat, "sst_lon": sst_lon,
    "t2m_lat": t2m_lat, "t2m_lon": t2m_lon,
    "z500_lat": z500_lat, "z500_lon": z500_lon,
}
for region in REGIONS:
    tag = "np" if region == "North Pacific" else "conus"
    output_payload[f"{tag}_original_onset_dates"] = onsets[region].values.astype("datetime64[D]")
    output_payload[f"{tag}_random_selected_onset_dates"] = random_samples[region]
    output_payload[f"{tag}_onset_selection_frequency"] = weights[region]
    output_payload[f"{tag}_sample_size_per_repetition"] = np.int32(random_samples[region].shape[1])
    for field_name in ["sst", "t2m", "z500"]:
        mean, low, high, sig = results[region][field_name]
        output_payload[f"{tag}_{field_name}_composite"] = mean
        output_payload[f"{tag}_{field_name}_bootstrap_2p5"] = low
        output_payload[f"{tag}_{field_name}_bootstrap_97p5"] = high
        output_payload[f"{tag}_{field_name}_significant_95pct"] = sig.astype(np.uint8)
np.savez_compressed(output_file, **output_payload)

# Plot: same layout and ranges as the main ERA5 surface-T/Z500 composite.
boxes = pd.read_csv(FOCUS_BOX_FILE)
boxes = boxes[
    (boxes["normalized_loading_threshold"] == 0.5)
    & (boxes["variation"] == 0)
]
z500_levels = np.arange(-Z500_LIMIT, Z500_LIMIT + Z500_INTERVAL, Z500_INTERVAL)
z500_levels = z500_levels[z500_levels != 0]
fig, axes = plt.subplots(
    len(LAGS), 2, figsize=(14, 3.0 * len(LAGS)),
    subplot_kw={"projection": ccrs.PlateCarree(central_longitude=180)},
    constrained_layout=True,
)
sst_shading = None
t2m_shading = None
for lag_index, lag in enumerate(LAGS):
    for region_index, region in enumerate(REGIONS):
        ax = axes[lag_index, region_index]
        sst, _, _, sst_sig = results[region]["sst"]
        t2m, _, _, t2m_sig = results[region]["t2m"]
        z500, _, _, z500_sig = results[region]["z500"]
        land_t2m = np.where(np.isfinite(sst[lag_index]), np.nan, t2m[lag_index])
        land_t2m_sig = np.where(np.isfinite(sst[lag_index]), False, t2m_sig[lag_index])
        sst_shading = ax.contourf(
            sst_lon, sst_lat, sst[lag_index],
            levels=np.linspace(0, SST_LIMIT, 11), cmap="YlOrRd", extend="both",
            transform=ccrs.PlateCarree(),
        )
        t2m_shading = ax.contourf(
            t2m_lon, t2m_lat, land_t2m,
            levels=np.linspace(0, T2M_LIMIT, 11), cmap="RdPu", extend="both",
            transform=ccrs.PlateCarree(),
        )
        # Draw the complete composite as continuous thin contours, then
        # overplot only significant segments with a heavier line. Masking
        # before the only contour call would make the contours look broken.
        contours = ax.contour(
            z500_lon, z500_lat, z500[lag_index],
            levels=z500_levels, colors="black", linewidths=0.55,
            transform=ccrs.PlateCarree(),
        )
        ax.clabel(contours, fontsize=6, inline=True, fmt="%d")
        significant_z500 = np.where(z500_sig[lag_index], z500[lag_index], np.nan)
        ax.contour(
            z500_lon, z500_lat, significant_z500,
            levels=z500_levels, colors="black", linewidths=1.45,
            transform=ccrs.PlateCarree(),
        )

        # Sparse black stippling marks surface-temperature grid cells whose
        # 95% year-block bootstrap interval excludes zero.
        sst_lon_grid, sst_lat_grid = np.meshgrid(sst_lon, sst_lat)
        t2m_lon_grid, t2m_lat_grid = np.meshgrid(t2m_lon, t2m_lat)
        sst_points = sst_sig[lag_index] & np.isfinite(sst[lag_index])
        ax.scatter(
            sst_lon_grid[::2, ::2][sst_points[::2, ::2]],
            sst_lat_grid[::2, ::2][sst_points[::2, ::2]],
            s=1.5, c="black", marker="o", linewidths=0,
            transform=ccrs.PlateCarree(), zorder=6,
        )
        ax.scatter(
            t2m_lon_grid[::2, ::2][land_t2m_sig[::2, ::2]],
            t2m_lat_grid[::2, ::2][land_t2m_sig[::2, ::2]],
            s=1.5, c="black", marker="o", linewidths=0,
            transform=ccrs.PlateCarree(), zorder=6,
        )

        ax.coastlines(linewidth=0.65, color="0.35")
        ax.add_feature(cfeature.BORDERS, linewidth=0.4, edgecolor="0.45")
        ax.add_feature(cfeature.STATES, linewidth=0.25, edgecolor="0.55")
        ax.set_extent([130, 290, 20, 70], crs=ccrs.PlateCarree())
        gridlines = ax.gridlines(
            draw_labels=True, linewidth=0.25, color="gray", alpha=0.45,
            linestyle="--",
        )
        gridlines.top_labels = False
        gridlines.right_labels = False
        box = boxes[boxes["region"] == region].iloc[0]
        ax.add_patch(mpatches.Rectangle(
            (box["box_west_degE"], box["box_south_degN"]),
            box["box_east_degE"] - box["box_west_degE"],
            box["box_north_degN"] - box["box_south_degN"],
            fill=False, edgecolor="limegreen", linewidth=1.4,
            transform=ccrs.PlateCarree(), zorder=10,
        ))
        n = random_samples[region].shape[1]
        ax.set_title(
            f"{'NP' if region_index == 0 else 'CONUS'} HW onset, lag "
            f"{lag:+d} days (random max N={n})",
            fontsize=9,
        )

fig.colorbar(sst_shading, ax=axes[:, 0], orientation="horizontal", shrink=0.65, pad=0.02).set_label(
    "Ocean SST anomaly (°C)"
)
fig.colorbar(t2m_shading, ax=axes[:, 1], orientation="horizontal", shrink=0.65, pad=0.02).set_label(
    "Land T2m anomaly (K)"
)
fig.suptitle(
    "ERA5/OISST surface-temperature and significant Z500 anomaly composites\n"
    f"mean of {NUMBER_SELECTION_REPETITIONS} random maximum onset samples "
    f"(minimum spacing {MINIMUM_ONSET_SPACING_DAYS} days); "
    "large dots: significant SST/T2m; thick contour segments: significant Z500 "
    "(95% year-block bootstrap CI excludes zero)",
    fontsize=14,
)
figure_file = FIGURE_DIR / "ERA5_OISST_random_maximum_20day_spaced_surfaceT_Z500_lag-20to15_step05.png"
fig.savefig(figure_file, dpi=DPI, bbox_inches="tight", facecolor="white")
plt.close(fig)

for region in REGIONS:
    print(
        region,
        "original onsets=", len(onsets[region]),
        "maximum 20-day-spaced N=", random_samples[region].shape[1],
        flush=True,
    )
print("Saved:", output_file, flush=True)
print("Saved:", figure_file, flush=True)
