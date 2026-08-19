#!/usr/bin/env python3

import os
import numpy as np
import pandas as pd


# Parameters
task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
runs = ["coupled", "fixed"]
run = runs[task_id]
event_dir = "./Detection/LENS/Outputs"
output_dir = "./Circulation/LENS/Outputs/" + run
focus_box_file = "./MCA/HW_focus_regions_lag00_mode1_thresholds0p4_0p5_0p6.csv"
focus_threshold = 0.5
focus_variation = 0
minimum_box_area_fraction = 0.20
earth_radius_km = 6371.0

if run == "coupled":
    regions = ["North Pacific", "CONUS"]
    event_files = [
        event_dir + "/MHW_NorthPacific_LENS_SST_coupled_events_JJA_402_2200.npz",
        event_dir + "/LHW_CONUS_LENS_TREFHT_coupled_events_JJA_402_2200.npz",
    ]
else:
    regions = ["CONUS"]
    event_files = [event_dir + "/LHW_CONUS_LENS_TREFHT_fixed_events_JJA_402_2200.npz"]

os.makedirs(output_dir, exist_ok=True)
boxes = pd.read_csv(focus_box_file)
boxes = boxes[
    (boxes["normalized_loading_threshold"] == focus_threshold)
    & (boxes["variation"] == focus_variation)
]

sample_rows = []
for region, event_file in zip(regions, event_files):
    box = boxes[boxes["region"] == region].iloc[0]
    events = np.load(event_file)
    lat = events["lat"]
    lon = events["lon"]
    focus_mask = (
        (lat[:, None] >= box["box_south_degN"])
        & (lat[:, None] <= box["box_north_degN"])
        & (lon[None, :] >= box["box_west_degE"])
        & (lon[None, :] <= box["box_east_degE"])
    )
    dlat = float(np.median(np.abs(np.diff(lat))))
    dlon = float(np.median(np.abs(np.diff(lon))))
    lat_south = np.maximum(-90, lat - dlat / 2)
    lat_north = np.minimum(90, lat + dlat / 2)
    area_by_lat = earth_radius_km ** 2 * np.deg2rad(dlon) * (
        np.sin(np.deg2rad(lat_north)) - np.sin(np.deg2rad(lat_south))
    )
    grid_area = np.broadcast_to(area_by_lat[:, None], focus_mask.shape)
    box_area = grid_area[focus_mask].sum()
    covered_area = (
        events["binary_label"].astype(bool)[:, focus_mask]
        * grid_area[focus_mask][None]
    ).sum(axis=1)
    fraction = covered_area / box_area
    selected = fraction > minimum_box_area_fraction
    daily = pd.DataFrame({
        "ordinal": events["event_day_ordinal"][selected],
        "date": events["event_day_date"][selected],
        "box_area_fraction": fraction[selected],
    })
    daily = daily.sort_values("box_area_fraction").groupby("ordinal", as_index=False).last()
    daily = daily.sort_values("ordinal")
    ordinals = daily["ordinal"].values.astype(np.int32)
    onset = ordinals[np.r_[True, np.diff(ordinals) > 1]]
    for sample_type, selected_ordinals in [("all_days", ordinals), ("onset_only", onset)]:
        for ordinal in selected_ordinals:
            row = daily[daily["ordinal"] == ordinal].iloc[0]
            sample_rows.append({
                "region": region, "sample_type": sample_type,
                "ordinal": int(ordinal), "date": row["date"],
                "box_area_fraction": row["box_area_fraction"],
                "minimum_box_area_fraction": minimum_box_area_fraction,
                "sample_size": len(selected_ordinals),
            })
    print(region + ": all days=" + str(len(ordinals)) + ", onsets=" + str(len(onset)), flush=True)

sample_file = output_dir + "/LENS_" + run + "_focusHW_sample_dates.csv"
pd.DataFrame(sample_rows).to_csv(sample_file, index=False)
print("Saved:", sample_file, flush=True)

# Composite fields are calculated by S1 with one union-index read.
