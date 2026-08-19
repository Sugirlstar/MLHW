#!/usr/bin/env python3
"""LENS surface-map and 40N Hovmoller random-declustered composites."""

from pathlib import Path
import csv

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import xarray as xr


ROOT = Path("./Circulation/RandomDeclusteredOnsetComposites")
FIGURE_DIR = ROOT / "Figures"
OUTPUT_DIR = ROOT / "Outputs"
ANOMALY_DIR = Path("./Data_preprocess/Outputs/LENS/Anomaly")
SAMPLE_DIR = Path("./Circulation/LENS/Outputs")
FOCUS_BOX_FILE = Path(
    "./MCA/"
    "HW_focus_regions_lag00_mode1_thresholds0p4_0p5_0p6.csv"
)

MAP_LAGS = np.arange(-20, 16, 5)
HOV_LAGS = np.arange(-20, 21)
MINIMUM_SPACING = 20
SELECTION_REPETITIONS = 200
RANDOM_SEED = 42
START_YEAR = 402
END_YEAR = 2200
NUMBER_YEARS = END_YEAR - START_YEAR + 1
SST_LIMIT = 2.0
TREFHT_LIMIT = 3.0
Z500_LIMIT = 50
Z500_INTERVAL = 5
DPI = 200

FILES = {
    "coupled_sst": (
        ANOMALY_DIR / "LENS_SSTanomaly_coupled_0402_2200_lon130E_70W_lat20N_70N_daily_1dg.nc",
        "SST",
    ),
    "coupled_trefht": (
        ANOMALY_DIR / "LENS_TREFHTanomaly_coupled_0402_2200_lon130E_70W_lat20N_70N_daily_1dg.nc",
        "TREFHT",
    ),
    "coupled_z500": (
        ANOMALY_DIR / "LENS_Z500anomaly_coupled_subtract_global_zonal_seasonal_0402_2200_lon130E_70W_lat20N_70N_daily_1dg.nc",
        "Z500",
    ),
    "fixed_trefht": (
        ANOMALY_DIR / "LENS_TREFHTanomaly_fixed_0402_2200_lon130E_70W_lat20N_70N_daily_1dg.nc",
        "TREFHT",
    ),
    "fixed_z500": (
        ANOMALY_DIR / "LENS_Z500anomaly_fixed_subtract_global_zonal_seasonal_0402_2200_lon130E_70W_lat20N_70N_daily_1dg.nc",
        "Z500",
    ),
}


def read_onsets(run, region):
    path = SAMPLE_DIR / run / f"LENS_{run}_focusHW_sample_dates.csv"
    with path.open(newline="") as handle:
        rows = csv.DictReader(handle)
        values = sorted({
            int(row["ordinal"])
            for row in rows
            if row["region"] == region and row["sample_type"] == "onset_only"
        })
    return np.asarray(values, dtype=np.int32)


def random_maximum_subset(ordinals, rng):
    chosen_all = []
    years = ordinals // 365
    for year in np.unique(years):
        values = ordinals[years == year]
        n = len(values)
        next_index = np.searchsorted(values, values + MINIMUM_SPACING, side="left")
        best = np.zeros(n + 1, dtype=np.int16)
        ways = [0] * (n + 1)
        ways[n] = 1
        for index in range(n - 1, -1, -1):
            take = 1 + int(best[next_index[index]])
            skip = int(best[index + 1])
            best[index] = max(take, skip)
            ways[index] = (
                (ways[next_index[index]] if take == best[index] else 0)
                + (ways[index + 1] if skip == best[index] else 0)
            )
        index = 0
        while index < n:
            take = 1 + int(best[next_index[index]])
            skip = int(best[index + 1])
            if take == skip:
                take_ways = ways[next_index[index]]
                choose = rng.random() < take_ways / (take_ways + ways[index + 1])
            else:
                choose = take > skip
            if choose:
                chosen_all.append(values[index])
                index = int(next_index[index])
            else:
                index += 1
    return np.asarray(sorted(chosen_all), dtype=np.int32)


def make_samples(ordinals, rng):
    samples = np.stack([
        random_maximum_subset(ordinals, rng)
        for _ in range(SELECTION_REPETITIONS)
    ])
    lookup = {int(value): index for index, value in enumerate(ordinals)}
    counts = np.zeros(len(ordinals), dtype=np.int32)
    for sample in samples:
        for value in sample:
            counts[lookup[int(value)]] += 1
    return samples, counts / SELECTION_REPETITIONS


def dataset_ordinals(ds):
    return (
        ds.time.dt.year.values.astype(np.int32) * 365
        + ds.time.dt.dayofyear.values.astype(np.int32) - 1
    )


def load_field_once(path, variable, map_needed, hov_needed):
    """Open once; load full-grid map dates and 40N Hovmoller dates."""
    ds = xr.open_dataset(path)
    file_ordinals = dataset_ordinals(ds)
    lookup = {int(value): index for index, value in enumerate(file_ordinals)}
    map_indices = np.asarray([lookup[int(value)] for value in map_needed])
    hov_indices = np.asarray([lookup[int(value)] for value in hov_needed])
    lat = ds.lat.values
    lon = ds.lon.values
    lat40_index = int(np.argmin(np.abs(lat - 40)))
    map_values = ds[variable].isel(time=map_indices).load().values.astype(np.float32)
    hov_values = ds[variable].isel(time=hov_indices, lat=lat40_index).load().values.astype(np.float32)
    ds.close()
    return (
        map_values, hov_values, lat, lon,
        {int(value): index for index, value in enumerate(map_needed)},
        {int(value): index for index, value in enumerate(hov_needed)},
    )


def composite_cluster_ci(values, lookup, onsets, weights, lags):
    """Weighted mean and 95% year-clustered normal CI at each grid cell."""
    shape = (len(lags), *values.shape[1:])
    mean_output = np.empty(shape, dtype=np.float32)
    lower_output = np.empty(shape, dtype=np.float32)
    upper_output = np.empty(shape, dtype=np.float32)
    significant_output = np.zeros(shape, dtype=bool)
    event_years = onsets // 365
    unique_years = np.unique(event_years)

    expand = (slice(None),) + (None,) * (values.ndim - 1)
    expanded_weights = weights[expand]
    for lag_index, lag in enumerate(lags):
        indices = np.asarray([lookup[int(value + lag)] for value in onsets])
        field = values[indices]
        finite = np.isfinite(field)
        denominator = (finite * expanded_weights).sum(axis=0)
        numerator = (np.where(finite, field, 0.0) * expanded_weights).sum(axis=0)
        mean = np.divide(
            numerator, denominator, out=np.full_like(numerator, np.nan),
            where=denominator > 0,
        )
        score_square_sum = np.zeros_like(mean, dtype=np.float64)
        cluster_count = np.zeros_like(mean, dtype=np.int32)
        for year in unique_years:
            selected = event_years == year
            valid_weight = (finite[selected] * expanded_weights[selected]).sum(axis=0)
            score = (
                np.where(finite[selected], field[selected] - mean, 0.0)
                * expanded_weights[selected]
            ).sum(axis=0)
            score_square_sum += score.astype(np.float64) ** 2
            cluster_count += valid_weight > 0
        correction = np.divide(
            cluster_count, cluster_count - 1,
            out=np.ones_like(mean, dtype=np.float64), where=cluster_count > 1,
        )
        standard_error = np.divide(
            np.sqrt(correction * score_square_sum), denominator,
            out=np.full_like(mean, np.nan, dtype=np.float64), where=denominator > 0,
        )
        lower = mean - 1.96 * standard_error
        upper = mean + 1.96 * standard_error
        mean_output[lag_index] = mean
        lower_output[lag_index] = lower
        upper_output[lag_index] = upper
        significant_output[lag_index] = (lower > 0) | (upper < 0)
    return mean_output, lower_output, upper_output, significant_output


def longitude_label(value, position):
    if value == 180:
        return "180°"
    return f"{int(value)}°E" if value < 180 else f"{int(360 - value)}°W"


rng = np.random.default_rng(RANDOM_SEED)
onsets = {
    "coupled_np": read_onsets("coupled", "North Pacific"),
    "coupled_conus": read_onsets("coupled", "CONUS"),
    "fixed_conus": read_onsets("fixed", "CONUS"),
}
random_samples = {}
weights = {}
for key, values in onsets.items():
    random_samples[key], weights[key] = make_samples(values, rng)
    print(key, "original", len(values), "random maximum N", random_samples[key].shape[1], flush=True)

map_needed_coupled = np.unique(np.concatenate([
    values[:, None] + MAP_LAGS[None, :]
    for values in [onsets["coupled_np"], onsets["coupled_conus"]]
])).astype(np.int32)
hov_needed_coupled = np.unique(
    onsets["coupled_conus"][:, None] + HOV_LAGS[None, :]
).astype(np.int32)
map_needed_fixed = np.unique(
    onsets["fixed_conus"][:, None] + MAP_LAGS[None, :]
).astype(np.int32)
hov_needed_fixed = np.unique(
    onsets["fixed_conus"][:, None] + HOV_LAGS[None, :]
).astype(np.int32)

surface_results = {"coupled_np": {}, "coupled_conus": {}}
hov_results = {"coupled_conus": {}, "fixed_conus": {}}
coordinates = {}

for field_key in ["coupled_sst", "coupled_trefht", "coupled_z500"]:
    path, variable = FILES[field_key]
    print("Opening once:", path, flush=True)
    map_values, hov_values, lat, lon, map_lookup, hov_lookup = load_field_once(
        path, variable, map_needed_coupled, hov_needed_coupled
    )
    coordinates[field_key] = (lat, lon)
    short = field_key.split("_", 1)[1]
    for reference in ["coupled_np", "coupled_conus"]:
        surface_results[reference][short] = composite_cluster_ci(
            map_values, map_lookup, onsets[reference], weights[reference], MAP_LAGS
        )
    hov_results["coupled_conus"][short] = composite_cluster_ci(
        hov_values, hov_lookup, onsets["coupled_conus"],
        weights["coupled_conus"], HOV_LAGS,
    )
    del map_values, hov_values

for field_key in ["fixed_trefht", "fixed_z500"]:
    path, variable = FILES[field_key]
    print("Opening once:", path, flush=True)
    map_values, hov_values, lat, lon, map_lookup, hov_lookup = load_field_once(
        path, variable, map_needed_fixed, hov_needed_fixed
    )
    coordinates[field_key] = (lat, lon)
    short = field_key.split("_", 1)[1]
    hov_results["fixed_conus"][short] = composite_cluster_ci(
        hov_values, hov_lookup, onsets["fixed_conus"], weights["fixed_conus"], HOV_LAGS
    )
    del map_values, hov_values

# Save all numerical fields and random samples.
payload = {
    "map_lags": MAP_LAGS, "hov_lags": HOV_LAGS,
    "minimum_spacing_days": np.int16(MINIMUM_SPACING),
    "selection_repetitions": np.int32(SELECTION_REPETITIONS),
    "random_seed": np.int64(RANDOM_SEED),
}
for key in onsets:
    payload[f"{key}_original_onset_ordinals"] = onsets[key]
    payload[f"{key}_random_selected_onset_ordinals"] = random_samples[key]
    payload[f"{key}_selection_frequency"] = weights[key]
for reference, fields in surface_results.items():
    for field, result in fields.items():
        for suffix, array in zip(["mean", "ci_lower", "ci_upper", "significant"], result):
            payload[f"surface_{reference}_{field}_{suffix}"] = array.astype(np.uint8) if suffix == "significant" else array
for reference, fields in hov_results.items():
    for field, result in fields.items():
        for suffix, array in zip(["mean", "ci_lower", "ci_upper", "significant"], result):
            payload[f"hov_{reference}_{field}_{suffix}"] = array.astype(np.uint8) if suffix == "significant" else array
for key, (lat, lon) in coordinates.items():
    payload[f"{key}_lat"] = lat
    payload[f"{key}_lon"] = lon
output_file = OUTPUT_DIR / "LENS_random_maximum_20day_spaced_surface_and_Hovmoller.npz"
np.savez_compressed(output_file, **payload)

# Surface map figure: coupled NP onset and coupled CONUS onset.
boxes = pd.read_csv(FOCUS_BOX_FILE)
boxes = boxes[(boxes["normalized_loading_threshold"] == 0.5) & (boxes["variation"] == 0)]
zlevels = np.arange(-Z500_LIMIT, Z500_LIMIT + Z500_INTERVAL, Z500_INTERVAL)
zlevels = zlevels[zlevels != 0]
fig, axes = plt.subplots(
    len(MAP_LAGS), 2, figsize=(14, 3.0 * len(MAP_LAGS)),
    subplot_kw={"projection": ccrs.PlateCarree(central_longitude=180)},
    constrained_layout=True,
)
sst_lat, sst_lon = coordinates["coupled_sst"]
t_lat, t_lon = coordinates["coupled_trefht"]
z_lat, z_lon = coordinates["coupled_z500"]
for lag_index, lag in enumerate(MAP_LAGS):
    for column, reference in enumerate(["coupled_np", "coupled_conus"]):
        ax = axes[lag_index, column]
        sst, _, _, sst_sig = surface_results[reference]["sst"]
        trefht, _, _, trefht_sig = surface_results[reference]["trefht"]
        z500, _, _, z500_sig = surface_results[reference]["z500"]
        land_t = np.where(np.isfinite(sst[lag_index]), np.nan, trefht[lag_index])
        land_sig = np.where(np.isfinite(sst[lag_index]), False, trefht_sig[lag_index])
        sst_shading = ax.contourf(sst_lon, sst_lat, sst[lag_index], levels=np.linspace(0, SST_LIMIT, 11), cmap="YlOrRd", extend="both", transform=ccrs.PlateCarree())
        t_shading = ax.contourf(t_lon, t_lat, land_t, levels=np.linspace(0, TREFHT_LIMIT, 11), cmap="RdPu", extend="both", transform=ccrs.PlateCarree())
        full = ax.contour(z_lon, z_lat, z500[lag_index], levels=zlevels, colors="black", linewidths=0.55, transform=ccrs.PlateCarree())
        ax.clabel(full, fontsize=6, inline=True, fmt="%d")
        ax.contour(z_lon, z_lat, np.where(z500_sig[lag_index], z500[lag_index], np.nan), levels=zlevels, colors="black", linewidths=1.45, transform=ccrs.PlateCarree())
        slon, slat = np.meshgrid(sst_lon, sst_lat)
        tlon, tlat = np.meshgrid(t_lon, t_lat)
        ocean_sig = sst_sig[lag_index] & np.isfinite(sst[lag_index])
        ax.scatter(slon[::2, ::2][ocean_sig[::2, ::2]], slat[::2, ::2][ocean_sig[::2, ::2]], s=1.5, c="black", linewidths=0, transform=ccrs.PlateCarree(), zorder=6)
        ax.scatter(tlon[::2, ::2][land_sig[::2, ::2]], tlat[::2, ::2][land_sig[::2, ::2]], s=1.5, c="black", linewidths=0, transform=ccrs.PlateCarree(), zorder=6)
        ax.coastlines(linewidth=0.65, color="0.35")
        ax.add_feature(cfeature.BORDERS, linewidth=0.4, edgecolor="0.45")
        ax.add_feature(cfeature.STATES, linewidth=0.25, edgecolor="0.55")
        ax.set_extent([130, 290, 20, 70], crs=ccrs.PlateCarree())
        gl = ax.gridlines(draw_labels=True, linewidth=0.25, color="gray", alpha=0.45, linestyle="--")
        gl.top_labels = False
        gl.right_labels = False
        region = "North Pacific" if column == 0 else "CONUS"
        box = boxes[boxes["region"] == region].iloc[0]
        ax.add_patch(mpatches.Rectangle((box["box_west_degE"], box["box_south_degN"]), box["box_east_degE"] - box["box_west_degE"], box["box_north_degN"] - box["box_south_degN"], fill=False, edgecolor="limegreen", linewidth=1.4, transform=ccrs.PlateCarree(), zorder=10))
        ax.set_title(f"Coupled {'NP' if column == 0 else 'CONUS'} HW onset, lag {lag:+d} days (random max N={random_samples[reference].shape[1]})", fontsize=9)
fig.colorbar(sst_shading, ax=axes[:, 0], orientation="horizontal", shrink=0.65, pad=0.02).set_label("Ocean SST anomaly (°C)")
fig.colorbar(t_shading, ax=axes[:, 1], orientation="horizontal", shrink=0.65, pad=0.02).set_label("Land TREFHT anomaly (K)")
fig.suptitle("LENS coupled surface-temperature and Z500 anomaly composites\nmean of 200 random maximum onset samples (minimum spacing 20 days); dots: significant SST/TREFHT; thick contours: significant Z500", fontsize=14)
surface_figure = FIGURE_DIR / "LENS_coupled_random_maximum_20day_spaced_surfaceT_Z500_lag-20to15_step05.png"
fig.savefig(surface_figure, dpi=DPI, bbox_inches="tight", facecolor="white")
plt.close(fig)

# Paired 40N Hovmoller for CONUS onsets.
fig = plt.figure(figsize=(17, 12), constrained_layout=True)
grid = fig.add_gridspec(2, 3, width_ratios=[1, 0.025, 0.025], hspace=0.06, wspace=0.08)
axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0])]
hov_zlevels = zlevels
coupled_trefht_shading = None
fixed_trefht_shading = None
for panel, reference in enumerate(["coupled_conus", "fixed_conus"]):
    trefht, _, _, trefht_sig = hov_results[reference]["trefht"]
    z500, _, _, z500_sig = hov_results[reference]["z500"]
    lon = coordinates["coupled_trefht" if panel == 0 else "fixed_trefht"][1]
    if panel == 0:
        sst, _, _, sst_sig = hov_results[reference]["sst"]
        coupled_sst = axes[panel].contourf(lon, HOV_LAGS, sst, levels=30, cmap="coolwarm", extend="both")
        land_t = np.where(np.isfinite(sst), np.nan, trefht)
        land_sig = np.where(np.isfinite(sst), False, trefht_sig)
    else:
        land_t = trefht
        land_sig = trefht_sig
    trefht_shading = axes[panel].contourf(lon, HOV_LAGS, land_t, levels=30, cmap="PiYG_r", extend="both")
    if panel == 0:
        coupled_trefht_shading = trefht_shading
    else:
        fixed_trefht_shading = trefht_shading
    full = axes[panel].contour(lon, HOV_LAGS, z500, levels=hov_zlevels, colors="black", linewidths=0.8)
    axes[panel].clabel(full, inline=True, fontsize=11, fmt="%d")
    axes[panel].contour(lon, HOV_LAGS, np.where(z500_sig, z500, np.nan), levels=hov_zlevels, colors="black", linewidths=2.0)
    lon_grid, lag_grid = np.meshgrid(lon, HOV_LAGS)
    if panel == 0:
        ocean_sig = sst_sig & np.isfinite(sst)
        axes[panel].scatter(lon_grid[ocean_sig], lag_grid[ocean_sig], s=1.5, c="black", linewidths=0, zorder=6)
    axes[panel].scatter(lon_grid[land_sig], lag_grid[land_sig], s=1.5, c="black", linewidths=0, zorder=6)
    axes[panel].set_xlim(142, 285)
    axes[panel].set_ylim(-20, 20)
    axes[panel].set_xticks([160, 180, 200, 220, 240, 260, 280])
    axes[panel].xaxis.set_major_formatter(FuncFormatter(longitude_label))
    axes[panel].set_ylabel("Time lag (days)", fontsize=20)
    axes[panel].tick_params(axis="both", labelsize=17, width=1.4, length=7)
    axes[panel].axhline(0, color="gray", linewidth=1.5, linestyle="--", zorder=10)
axes[0].set_title(f"(a) Fully-coupled CESM, random max N={random_samples['coupled_conus'].shape[1]}", fontsize=21, loc="left")
axes[1].set_title(f"(b) Fixed-SST CESM, random max N={random_samples['fixed_conus'].shape[1]}", fontsize=21, loc="left")
axes[1].set_xlabel("Longitude", fontsize=20)
sst_cax = fig.add_subplot(grid[0, 1])
ct_cax = fig.add_subplot(grid[0, 2])
fig.add_subplot(grid[1, 1]).axis("off")
ft_cax = fig.add_subplot(grid[1, 2])
fig.colorbar(coupled_sst, cax=sst_cax).set_label("SST anomaly (°C)", fontsize=19)
ct = fig.colorbar(coupled_trefht_shading, cax=ct_cax)
ct.set_label("TREFHT anomaly (K)", fontsize=19)
ft = fig.colorbar(fixed_trefht_shading, cax=ft_cax)
ft.set_label("TREFHT anomaly (K)", fontsize=19)
fig.suptitle("LENS 40N Hovmöller composites relative to CONUS focus-region LHW onset\nmean of 200 random maximum onset samples (minimum spacing 20 days); dots: significant SST/TREFHT; thick contours: significant Z500", fontsize=20)
hov_figure = FIGURE_DIR / "LENS_paired_random_maximum_20day_spaced_Hovmoller_40N_TREFHT_SST_Z500_lag-20to20.png"
fig.savefig(hov_figure, dpi=DPI, bbox_inches="tight", facecolor="white")
plt.close(fig)

print("Saved:", output_file, flush=True)
print("Saved:", surface_figure, flush=True)
print("Saved:", hov_figure, flush=True)
