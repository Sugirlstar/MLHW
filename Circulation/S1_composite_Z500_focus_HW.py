#!/usr/bin/env python3
"""Composite daily Z500 around HW days covering >20% of a focus box."""

import os
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import cartopy.crs as ccrs
import cartopy.feature as cfeature


# =============================================================================
# Parameters
# =============================================================================

daily_z500_file = "./Circulation/ERA5_Z500_daily_1deg_lon130E_70W_lat20N_70N_1979_2021.nc"
daily_z500_anomaly_file = "./Circulation/ERA5_Z500anomaly_subtractseasonal_daily_1deg_lon130E_70W_lat20N_70N_1979_2021.nc"
focus_box_file = "./MCA/HW_focus_regions_lag00_mode1_thresholds0p4_0p5_0p6.csv"
np_event_file = "./Detection/Outputs/MHW_NorthPacific_OISST_events_JJA_1982_2021.npz"
conus_event_file = "./Detection/Outputs/LHW_CONUS_ERA5_T2m_events_JJA_1982_2021.npz"

output_dir = "./Circulation"
figure_dir = "./Circulation/Figures"
output_composite = output_dir + "/Z500_composites_focusHW_JJA_1982_2021_lag-10to10.npz"
output_samples = output_dir + "/Z500_composite_focusHW_sample_dates.csv"

focus_threshold = 0.5
focus_variation = 0
minimum_box_area_fraction = 0.20
earth_radius_km = 6371.0
lags = np.arange(-10, 11, 2)
gravity = 9.80665
anomaly_limit_m = 30
anomaly_tick_interval_m = 10
dpi = 250


os.makedirs(output_dir, exist_ok=True)
os.makedirs(figure_dir, exist_ok=True)

boxes = pd.read_csv(focus_box_file)
boxes = boxes[
    (boxes["normalized_loading_threshold"] == focus_threshold)
    & (boxes["variation"] == focus_variation)
]

regions = ["North Pacific", "CONUS"]
event_files = [np_event_file, conus_event_file]
all_dates = []
onset_dates = []
sample_rows = []

for region, event_file in zip(regions, event_files):
    box = boxes[boxes["region"] == region].iloc[0]
    events = np.load(event_file)
    lat_selected = (
        (events["lat"] >= box["box_south_degN"])
        & (events["lat"] <= box["box_north_degN"])
    )
    lon_selected = (
        (events["lon"] >= box["box_west_degE"])
        & (events["lon"] <= box["box_east_degE"])
    )
    focus_mask = lat_selected[:, None] & lon_selected[None, :]

    lat = events["lat"]
    lon = events["lon"]
    dlat = float(np.median(np.abs(np.diff(lat))))
    dlon = float(np.median(np.abs(np.diff(lon))))
    lat_south = np.maximum(-90, lat - dlat / 2)
    lat_north = np.minimum(90, lat + dlat / 2)
    area_by_lat = (
        earth_radius_km ** 2 * np.deg2rad(dlon)
        * (np.sin(np.deg2rad(lat_north)) - np.sin(np.deg2rad(lat_south)))
    )
    grid_area = np.broadcast_to(area_by_lat[:, None], focus_mask.shape)
    box_area_km2 = grid_area[focus_mask].sum()
    covered_area_km2 = (
        events["binary_label"].astype(bool)[:, focus_mask]
        * grid_area[focus_mask][None, :]
    ).sum(axis=1)
    box_area_fraction = covered_area_km2 / box_area_km2
    selected = box_area_fraction > minimum_box_area_fraction

    daily = pd.DataFrame({
        "date": events["event_day_date"].astype("datetime64[D]")[selected],
        "box_area_fraction": box_area_fraction[selected],
    })
    daily = daily.groupby("date", as_index=False)["box_area_fraction"].max()
    daily = daily.sort_values("date")
    dates = daily["date"].values.astype("datetime64[D]")
    previous_gap = np.diff(dates).astype("timedelta64[D]").astype(int)
    onset = dates[np.r_[True, previous_gap > 1]]
    all_dates.append(dates)
    onset_dates.append(onset)

    for sample_type, selected_dates in [("all_days", dates), ("onset_only", onset)]:
        for date in selected_dates:
            sample_rows.append({
                "region": region,
                "sample_type": sample_type,
                "date": str(date),
                "sample_size": len(selected_dates),
                "focus_threshold": focus_threshold,
                "focus_variation": focus_variation,
                "minimum_box_area_fraction": minimum_box_area_fraction,
                "box_area_km2": box_area_km2,
                "box_area_fraction": float(daily.loc[
                    daily["date"] == date, "box_area_fraction"
                ].iloc[0]),
            })

pd.DataFrame(sample_rows).to_csv(output_samples, index=False)

print("Selected HW dates", flush=True)
for region_index, region in enumerate(regions):
    print(
        region + ": all days = " + str(len(all_dates[region_index]))
        + ", onset only = " + str(len(onset_dates[region_index])),
        flush=True,
    )

z500_data = xr.open_dataset(daily_z500_file)
anomaly_data = xr.open_dataset(daily_z500_anomaly_file)
lat = z500_data["lat"].values
lon = z500_data["lon"].values
available_dates = z500_data["time"].values.astype("datetime64[D]")
date_to_index = {date: index for index, date in enumerate(available_dates)}

z500 = z500_data["z"]
z500_anomaly = anomaly_data["z"]
composite_z500 = np.empty((2, 2, len(lags), len(lat), len(lon)), dtype=np.float32)
composite_anomaly = np.empty_like(composite_z500)
sample_sizes = np.empty((2, 2, len(lags)), dtype=np.int32)

for sample_index, date_groups in enumerate([all_dates, onset_dates]):
    for region_index, dates in enumerate(date_groups):
        for lag_index, lag in enumerate(lags):
            shifted_dates = dates + np.timedelta64(int(lag), "D")
            indices = [date_to_index[date] for date in shifted_dates if date in date_to_index]
            sample_sizes[sample_index, region_index, lag_index] = len(indices)
            composite_z500[sample_index, region_index, lag_index] = (
                z500.isel(time=indices).mean("time").values / gravity
            )
            composite_anomaly[sample_index, region_index, lag_index] = (
                z500_anomaly.isel(time=indices).mean("time").values
            )

np.savez_compressed(
    output_composite,
    lags=lags,
    regions=np.array(regions),
    sample_types=np.array(["all_days", "onset_only"]),
    sample_sizes=sample_sizes,
    z500_composite_m=composite_z500,
    z500_anomaly_composite_m=composite_anomaly,
    lat=lat,
    lon=lon,
    np_all_dates=all_dates[0],
    conus_all_dates=all_dates[1],
    np_onset_dates=onset_dates[0],
    conus_onset_dates=onset_dates[1],
    focus_threshold=np.float32(focus_threshold),
    focus_variation=np.int16(focus_variation),
)


# =============================================================================
# Figures: Z500 anomaly shading
# =============================================================================

anomaly_levels = np.linspace(-anomaly_limit_m, anomaly_limit_m, 19)
for sample_index, sample_type in enumerate(["all_days", "onset_only"]):
    fig, axes = plt.subplots(
        len(lags), 2, figsize=(14, 3.0 * len(lags)),
        subplot_kw={"projection": ccrs.PlateCarree(central_longitude=180)},
        constrained_layout=True,
    )
    shading = None
    for lag_index, lag in enumerate(lags):
        for region_index, region in enumerate(regions):
            ax = axes[lag_index, region_index]
            shading = ax.contourf(
                lon, lat, composite_anomaly[sample_index, region_index, lag_index],
                levels=anomaly_levels, cmap="RdBu_r", extend="both",
                transform=ccrs.PlateCarree(),
            )
            ax.coastlines(linewidth=0.65)
            ax.add_feature(cfeature.BORDERS, linewidth=0.4)
            ax.add_feature(cfeature.STATES, linewidth=0.2)
            ax.set_extent([130, 290, 20, 70], crs=ccrs.PlateCarree())
            focus_box = boxes[boxes["region"] == region].iloc[0]
            ax.add_patch(mpatches.Rectangle(
                (focus_box["box_west_degE"], focus_box["box_south_degN"]),
                focus_box["box_east_degE"] - focus_box["box_west_degE"],
                focus_box["box_north_degN"] - focus_box["box_south_degN"],
                fill=False, edgecolor="limegreen", linewidth=1.4,
                transform=ccrs.PlateCarree(), zorder=10,
            ))
            gridlines = ax.gridlines(
                draw_labels=True, linewidth=0.25, color="gray", alpha=0.45,
                linestyle="--",
            )
            gridlines.top_labels = False
            gridlines.right_labels = False
            ax.set_title(
                region + " HW, lag " + ("+" if lag > 0 else "") + str(lag)
                + " days (N=" + str(sample_sizes[sample_index, region_index, lag_index]) + ")",
                fontsize=9,
            )

    colorbar = fig.colorbar(shading, ax=axes, orientation="horizontal", shrink=0.55, pad=0.02)
    colorbar.set_ticks(np.arange(
        -anomaly_limit_m, anomaly_limit_m + 1, anomaly_tick_interval_m
    ))
    colorbar.set_label("Z500 anomaly (m)")
    figure_title = "Z500 composite relative to focus-region HW (>20% box-area coverage) "
    figure_title += "days" if sample_type == "all_days" else "onset days"
    fig.suptitle(figure_title, fontsize=15)
    output_figure = figure_dir + "/Z500_composite_focusHW_" + sample_type + ".png"
    fig.savefig(output_figure, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", output_figure, flush=True)

print("Saved:", output_composite, flush=True)
print("Saved:", output_samples, flush=True)
