#!/usr/bin/env python3
"""Select focus-region HW days requiring >20% box-area coverage."""

import os
import numpy as np
import pandas as pd


# =============================================================================
# Parameters
# =============================================================================

focus_box_file = "./MCA/HW_focus_regions_lag00_mode1_thresholds0p4_0p5_0p6.csv"
np_event_file = "./Detection/Outputs/MHW_NorthPacific_OISST_events_JJA_1982_2021.npz"
conus_event_file = "./Detection/Outputs/LHW_CONUS_ERA5_T2m_events_JJA_1982_2021.npz"
output_file = (
    "./NP_to_CONUS_OnsetProbability/Inputs/"
    "focusHW_area20pct_sample_dates.csv"
)

focus_threshold = 0.5
focus_variation = 0
minimum_box_area_fraction = 0.20
earth_radius_km = 6371.0


os.makedirs(os.path.dirname(output_file), exist_ok=True)

boxes = pd.read_csv(focus_box_file)
boxes = boxes[
    (boxes["normalized_loading_threshold"] == focus_threshold)
    & (boxes["variation"] == focus_variation)
]

rows = []
for region, event_file in [
    ("North Pacific", np_event_file),
    ("CONUS", conus_event_file),
]:
    box = boxes[boxes["region"] == region].iloc[0]
    events = np.load(event_file)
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
    grid_area = np.broadcast_to(area_by_lat[:, None], (len(lat), len(lon)))

    focus_mask = (
        (lat[:, None] >= box["box_south_degN"])
        & (lat[:, None] <= box["box_north_degN"])
        & (lon[None, :] >= box["box_west_degE"])
        & (lon[None, :] <= box["box_east_degE"])
    )
    box_area_km2 = grid_area[focus_mask].sum()
    covered_area_km2 = (
        events["binary_label"].astype(bool)[:, focus_mask]
        * grid_area[focus_mask][None, :]
    ).sum(axis=1)
    area_fraction = covered_area_km2 / box_area_km2
    selected = area_fraction > minimum_box_area_fraction

    dates = events["event_day_date"].astype("datetime64[D]")[selected]
    fractions = area_fraction[selected]
    order = np.argsort(dates)
    dates = dates[order]
    fractions = fractions[order]

    # Keep one row per calendar date. If more than one event overlaps on the
    # same date, retain the largest focus-box coverage fraction.
    daily = pd.DataFrame({"date": dates, "box_area_fraction": fractions})
    daily = daily.groupby("date", as_index=False)["box_area_fraction"].max()
    dates = daily["date"].values.astype("datetime64[D]")
    onset = np.r_[True, np.diff(dates).astype("timedelta64[D]").astype(int) > 1]

    for sample_type, keep in [
        ("all_days", np.ones(len(daily), dtype=bool)),
        ("onset_only", onset),
    ]:
        selected_daily = daily.loc[keep]
        for _, item in selected_daily.iterrows():
            rows.append({
                "region": region,
                "sample_type": sample_type,
                "date": str(pd.Timestamp(item["date"]).date()),
                "box_area_fraction": item["box_area_fraction"],
                "minimum_box_area_fraction": minimum_box_area_fraction,
                "sample_size": len(selected_daily),
                "focus_threshold": focus_threshold,
                "focus_variation": focus_variation,
                "box_area_km2": box_area_km2,
            })

    print(
        region + ": all days = " + str(len(daily))
        + ", onset only = " + str(onset.sum())
        + ", box area = " + str(round(box_area_km2)) + " km2",
        flush=True,
    )

pd.DataFrame(rows).to_csv(output_file, index=False)
print("Saved:", output_file, flush=True)
