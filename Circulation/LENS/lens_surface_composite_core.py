"""Shared LENS surface-temperature/Z500 composite plotting."""

import os
import time
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import cartopy.crs as ccrs
import cartopy.feature as cfeature


def make_color_levels(values, diverging):
    values = values[np.isfinite(values)]
    low = np.nanpercentile(values, 1) if diverging else 0.0
    high = np.nanpercentile(values, 99)
    span = high - low
    raw_step = span / 10
    power = 10 ** np.floor(np.log10(raw_step))
    scaled = raw_step / power
    multiplier = 1 if scaled <= 1 else 2 if scaled <= 2 else 2.5 if scaled <= 2.5 else 5 if scaled <= 5 else 10
    step = multiplier * power
    low = np.floor(low / step) * step if diverging else 0.0
    high = np.ceil(high / step) * step
    return np.arange(low, high + step * 0.5, step)


def run_surface_composite(run, variant, lags, diverging):
    anomaly_dir = "./Data_preprocess/Outputs/LENS/Anomaly"
    circulation_dir = "./Circulation/LENS/Outputs/" + run
    figure_dir = "./Circulation/LENS/Figures/" + run
    focus_box_file = "./MCA/HW_focus_regions_lag00_mode1_thresholds0p4_0p5_0p6.csv"
    sample_file = circulation_dir + "/LENS_" + run + "_focusHW_sample_dates.csv"
    z500_file = anomaly_dir + "/LENS_Z500anomaly_" + run + "_subtract_global_zonal_seasonal_0402_2200_lon130E_70W_lat20N_70N_daily_1dg.nc"
    trefht_file = anomaly_dir + "/LENS_TREFHTanomaly_" + run + "_0402_2200_lon130E_70W_lat20N_70N_daily_1dg.nc"
    sst_file = anomaly_dir + "/LENS_SSTanomaly_coupled_0402_2200_lon130E_70W_lat20N_70N_daily_1dg.nc"
    focus_threshold = 0.5
    focus_variation = 0
    dpi = 200
    z500_limit = 50
    z500_interval = 5

    samples = pd.read_csv(sample_file)
    regions = ["North Pacific", "CONUS"] if run == "coupled" else ["CONUS"]
    onset_ordinals = [
        samples[(samples["region"] == region) & (samples["sample_type"] == "onset_only")]["ordinal"].drop_duplicates().sort_values().values.astype(np.int32)
        for region in regions
    ]

    trefht_data = xr.open_dataset(trefht_file)
    z500_data = xr.open_dataset(z500_file)
    sst_data = xr.open_dataset(sst_file) if run == "coupled" else None
    # Collect every region/lag request first. Each large variable is then read
    # once at the union of those dates, and composites are averaged in memory.
    target_ordinals = {}
    for region_index, event_ordinals in enumerate(onset_ordinals):
        for lag_index, lag in enumerate(lags):
            target_ordinals[(region_index, lag_index)] = event_ordinals + int(lag)
    all_needed_ordinals = np.unique(np.concatenate(list(target_ordinals.values())))

    def read_union(dataset, variable):
        file_ordinals = (
            dataset.time.dt.year.values.astype(np.int32) * 365
            + dataset.time.dt.dayofyear.values.astype(np.int32) - 1
        )
        ordinal_to_file_index = {
            ordinal: index for index, ordinal in enumerate(file_ordinals)
        }
        indices = np.array(
            [ordinal_to_file_index[int(value)] for value in all_needed_ordinals],
            dtype=np.int32,
        )
        start = time.time()
        values = dataset[variable].isel(time=indices).load().values
        print(
            variable + " single union read minutes:",
            round((time.time() - start) / 60, 2), flush=True,
        )
        return values

    requested_slices = sum(len(values) for values in target_ordinals.values())
    print("Run/variant:", run, variant, flush=True)
    print("Region-lag requests before union:", requested_slices, flush=True)
    print("Unique dates read once per variable:", len(all_needed_ordinals), flush=True)
    trefht_subset = read_union(trefht_data, "TREFHT")
    z500_subset = read_union(z500_data, "Z500")
    sst_subset = read_union(sst_data, "SST") if run == "coupled" else None
    ordinal_to_subset_index = {
        ordinal: index for index, ordinal in enumerate(all_needed_ordinals)
    }
    shape = (len(regions), len(lags), len(trefht_data.lat), len(trefht_data.lon))
    trefht_composite = np.empty(shape, dtype=np.float32)
    z500_composite = np.empty(shape, dtype=np.float32)
    sst_composite = np.empty(shape, dtype=np.float32) if run == "coupled" else None
    sample_sizes = np.empty((len(regions), len(lags)), dtype=np.int32)

    for region_index, event_ordinals in enumerate(onset_ordinals):
        for lag_index, lag in enumerate(lags):
            indices = np.array([
                ordinal_to_subset_index[int(value)]
                for value in target_ordinals[(region_index, lag_index)]
            ], dtype=np.int32)
            trefht_composite[region_index, lag_index] = np.nanmean(
                trefht_subset[indices], axis=0
            )
            z500_composite[region_index, lag_index] = np.nanmean(
                z500_subset[indices], axis=0
            )
            if run == "coupled":
                sst_composite[region_index, lag_index] = np.nanmean(
                    sst_subset[indices], axis=0
                )
            sample_sizes[region_index, lag_index] = len(indices)

    output_file = circulation_dir + "/LENS_" + run + "_surfaceT_Z500_focusHW_onset_" + variant + ".npz"
    output = {
        "lags": lags, "regions": np.array(regions), "sample_sizes": sample_sizes,
        "trefht_anomaly_composite_k": trefht_composite,
        "z500_anomaly_composite_m": z500_composite,
        "lat": trefht_data.lat.values, "lon": trefht_data.lon.values,
        "number_requested_slices": np.int64(requested_slices),
        "number_unique_slices": np.int64(len(all_needed_ordinals)),
    }
    if run == "coupled":
        output["sst_anomaly_composite_c"] = sst_composite
    np.savez_compressed(output_file, **output)

    boxes = pd.read_csv(focus_box_file)
    boxes = boxes[(boxes["normalized_loading_threshold"] == focus_threshold) & (boxes["variation"] == focus_variation)]
    z500_levels = np.arange(-z500_limit, z500_limit + z500_interval, z500_interval)
    z500_levels = z500_levels[z500_levels != 0]
    if run == "coupled":
        fig = plt.figure(figsize=(14, 3 * len(lags) + 2.2), constrained_layout=True)
        grid = fig.add_gridspec(
            len(lags) + 2, len(regions),
            height_ratios=[1] * len(lags) + [0.045, 0.045],
        )
        axes = np.empty((len(lags), len(regions)), dtype=object)
        for lag_index in range(len(lags)):
            for region_index in range(len(regions)):
                axes[lag_index, region_index] = fig.add_subplot(
                    grid[lag_index, region_index],
                    projection=ccrs.PlateCarree(central_longitude=180),
                )
        sst_colorbars = [None] * len(regions)
        trefht_colorbars = [None] * len(regions)
        sst_levels_by_region = []
        trefht_levels_by_region = []
        for region_index in range(len(regions)):
            ocean_values = sst_composite[region_index]
            land_mask = ~np.any(np.isfinite(ocean_values), axis=0)
            land_values = trefht_composite[region_index][:, land_mask]
            sst_levels_by_region.append(make_color_levels(ocean_values, diverging))
            trefht_levels_by_region.append(make_color_levels(land_values, diverging))
            print(
                regions[region_index] + " color ranges: SST "
                + str((sst_levels_by_region[-1][0], sst_levels_by_region[-1][-1]))
                + ", land TREFHT "
                + str((trefht_levels_by_region[-1][0], trefht_levels_by_region[-1][-1])),
                flush=True,
            )
    else:
        fig, axes = plt.subplots(
            len(lags), len(regions), figsize=(7 * len(regions), 3 * len(lags)),
            squeeze=False, subplot_kw={"projection": ccrs.PlateCarree(central_longitude=180)},
            constrained_layout=True,
        )

    for lag_index, lag in enumerate(lags):
        for region_index, region in enumerate(regions):
            ax = axes[lag_index, region_index]
            if run == "coupled":
                sst_field = sst_composite[region_index, lag_index]
                land_trefht = np.where(np.isfinite(sst_field), np.nan, trefht_composite[region_index, lag_index])
                if diverging:
                    sst_cmap, trefht_cmap = "coolwarm", "PiYG_r"
                else:
                    sst_cmap, trefht_cmap = "YlOrRd", "RdPu"
                sst_levels = sst_levels_by_region[region_index]
                trefht_levels = trefht_levels_by_region[region_index]
                sst_shading = ax.contourf(trefht_data.lon, trefht_data.lat, sst_field, levels=sst_levels, cmap=sst_cmap, extend="both", transform=ccrs.PlateCarree())
                trefht_shading = ax.contourf(trefht_data.lon, trefht_data.lat, land_trefht, levels=trefht_levels, cmap=trefht_cmap, extend="both", transform=ccrs.PlateCarree())
                sst_colorbars[region_index] = sst_shading
                trefht_colorbars[region_index] = trefht_shading
            else:
                if diverging:
                    levels, cmap = np.arange(-2.4, 2.401, 0.3), "PiYG_r"
                else:
                    levels, cmap = np.linspace(0, 3, 11), "RdPu"
                trefht_shading = ax.contourf(trefht_data.lon, trefht_data.lat, trefht_composite[region_index, lag_index], levels=levels, cmap=cmap, extend="both", transform=ccrs.PlateCarree())

            contours = ax.contour(trefht_data.lon, trefht_data.lat, z500_composite[region_index, lag_index], levels=z500_levels, colors="black", linewidths=0.7, transform=ccrs.PlateCarree())
            ax.clabel(contours, fontsize=6, inline=True, fmt="%d")
            ax.coastlines(color="0.35", linewidth=0.6)
            ax.add_feature(cfeature.BORDERS, edgecolor="0.45", linewidth=0.35)
            ax.add_feature(cfeature.STATES, edgecolor="0.55", linewidth=0.2)
            ax.set_extent([130, 290, 20, 70], crs=ccrs.PlateCarree())
            box = boxes[boxes["region"] == region].iloc[0]
            ax.add_patch(mpatches.Rectangle((box["box_west_degE"], box["box_south_degN"]), box["box_east_degE"] - box["box_west_degE"], box["box_north_degN"] - box["box_south_degN"], fill=False, edgecolor="limegreen", linewidth=1.3, transform=ccrs.PlateCarree()))
            ax.set_title(region + " HW onset, lag " + str(lag) + " (N=" + str(sample_sizes[region_index, lag_index]) + ")")

    if run == "coupled":
        for region_index, region in enumerate(regions):
            sst_cax = fig.add_subplot(grid[-2, region_index])
            trefht_cax = fig.add_subplot(grid[-1, region_index])
            fig.colorbar(
                sst_colorbars[region_index], cax=sst_cax, orientation="horizontal",
                label=region + " Ocean SST anomaly (degC)",
            )
            fig.colorbar(
                trefht_colorbars[region_index], cax=trefht_cax, orientation="horizontal",
                label=region + " land TREFHT anomaly (K)",
            )
    else:
        plt.colorbar(trefht_shading, ax=axes, orientation="horizontal", shrink=0.65, label="TREFHT anomaly (K)")
    fig.suptitle("LENS " + run + " surface temperature and Z500 anomaly: " + variant)
    os.makedirs(figure_dir, exist_ok=True)
    figure_file = figure_dir + "/LENS_" + run + "_surfaceT_Z500_focusHW_onset_" + variant + ".png"
    fig.savefig(figure_file, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Sample sizes:", sample_sizes, flush=True)
    print("Saved:", output_file, flush=True)
    print("Saved:", figure_file, flush=True)
