"""Heatwave detection for long no-leap LENS simulations."""

import os
import numpy as np
import pandas as pd
import xarray as xr
import regionmask
from scipy.ndimage import label


earth_radius_km = 6371.0


def detect_one_field(
    input_file, variable, output_dir, event_type, source_name,
    lat_min, lat_max, lon_min, lon_max, ocean_only,
    start_year, end_year, months, season_name, percentile,
    min_area_km2, max_centroid_shift_deg, min_duration_days,
):
    dataset = xr.open_dataset(input_file)
    field = dataset[variable].sel(
        lat=slice(lat_min, lat_max), lon=slice(lon_min, lon_max)
    )
    keep = (
        field.time.dt.month.isin(months)
        & (field.time.dt.year >= start_year)
        & (field.time.dt.year <= end_year)
    )
    field = field.where(keep, drop=True).transpose("time", "lat", "lon").load()
    dataset.close()

    years = field.time.dt.year.values.astype(np.int32)
    month = field.time.dt.month.values.astype(np.int16)
    day = field.time.dt.day.values.astype(np.int16)
    dayofyear = field.time.dt.dayofyear.values.astype(np.int16)
    ordinal = years * 365 + dayofyear - 1
    date_string = np.array([
        f"{year:04d}-{month_value:02d}-{day_value:02d}"
        for year, month_value, day_value in zip(years, month, day)
    ])

    lat = field.lat.values
    lon = field.lon.values
    values = field.values.astype(np.float32)
    analysis_years = np.arange(start_year, end_year + 1)
    days_per_season = int(np.sum(years == start_year))
    values_by_year = []
    for year in analysis_years:
        year_values = values[years == year]
        if len(year_values) != days_per_season:
            raise ValueError(
                str(year) + " has " + str(len(year_values))
                + " seasonal days; expected " + str(days_per_season)
            )
        values_by_year.append(year_values)
    values_by_year = np.stack(values_by_year)

    daily_mean = np.nanmean(values_by_year, axis=0).astype(np.float32)
    daily_p90 = np.nanpercentile(values_by_year, percentile, axis=0).astype(np.float32)
    anomaly = (values_by_year - daily_mean[None]).reshape(values.shape).astype(np.float32)
    exceedance = (values_by_year > daily_p90[None]).reshape(values.shape)

    countries = regionmask.defined_regions.natural_earth_v5_0_0.countries_110
    country_number = countries.mask(lon, lat, wrap_lon=180).values
    us_number = countries.map_keys("US")
    if ocean_only:
        region_mask = np.isnan(country_number)
    else:
        region_mask = country_number == us_number
    region_mask &= np.all(np.isfinite(anomaly), axis=0)

    dlat = abs(float(np.median(np.diff(lat))))
    dlon = abs(float(np.median(np.diff(lon))))
    lat_south = np.maximum(-90, lat - dlat / 2)
    lat_north = np.minimum(90, lat + dlat / 2)
    area_by_lat = (
        earth_radius_km ** 2 * np.deg2rad(dlon)
        * (np.sin(np.deg2rad(lat_north)) - np.sin(np.deg2rad(lat_south)))
    )
    grid_area = np.broadcast_to(area_by_lat[:, None], region_mask.shape)

    components_by_day = []
    for time_index in range(len(ordinal)):
        component_label, number = label(
            exceedance[time_index] & region_mask,
            structure=np.ones((3, 3), dtype=np.uint8),
        )
        daily_components = []
        for component_id in range(1, number + 1):
            rows, cols = np.where(component_label == component_id)
            weights = grid_area[rows, cols]
            area = weights.sum()
            if area > min_area_km2:
                daily_components.append({
                    "time_index": time_index,
                    "rows": rows,
                    "cols": cols,
                    "area_km2": float(area),
                    "centroid_lat": float(np.average(lat[rows], weights=weights)),
                    "centroid_lon": float(np.average(lon[cols], weights=weights)),
                })
        components_by_day.append(daily_components)

    active_tracks = []
    completed_tracks = []
    previous_ordinal = None
    for current_ordinal, daily_components in zip(ordinal, components_by_day):
        if previous_ordinal is not None and current_ordinal - previous_ordinal != 1:
            completed_tracks.extend(active_tracks)
            active_tracks = []

        possible_matches = []
        for track_index, track in enumerate(active_tracks):
            old = track[-1]
            for component_index, new in enumerate(daily_components):
                delta_lat = abs(new["centroid_lat"] - old["centroid_lat"])
                delta_lon = abs(new["centroid_lon"] - old["centroid_lon"])
                if delta_lat <= max_centroid_shift_deg and delta_lon <= max_centroid_shift_deg:
                    possible_matches.append((
                        np.hypot(delta_lat, delta_lon), track_index, component_index
                    ))

        used_tracks = set()
        used_components = set()
        matches = {}
        for distance, track_index, component_index in sorted(possible_matches):
            if track_index in used_tracks or component_index in used_components:
                continue
            used_tracks.add(track_index)
            used_components.add(component_index)
            matches[track_index] = component_index

        next_tracks = []
        for track_index, track in enumerate(active_tracks):
            if track_index in matches:
                track.append(daily_components[matches[track_index]])
                next_tracks.append(track)
            else:
                completed_tracks.append(track)
        for component_index, component in enumerate(daily_components):
            if component_index not in used_components:
                next_tracks.append([component])
        active_tracks = next_tracks
        previous_ordinal = current_ordinal

    completed_tracks.extend(active_tracks)
    events = [track for track in completed_tracks if len(track) >= min_duration_days]
    events.sort(key=lambda track: track[0]["time_index"])

    number_event_days = sum(len(event) for event in events)
    binary_label = np.zeros((number_event_days, len(lat), len(lon)), dtype=np.uint8)
    event_anomaly = np.full(binary_label.shape, np.nan, dtype=np.float32)
    event_day_event_id = np.empty(number_event_days, dtype=np.int32)
    event_day_ordinal = np.empty(number_event_days, dtype=np.int32)
    event_day_date = np.empty(number_event_days, dtype="U10")
    centroid_lat = np.empty(number_event_days, dtype=np.float32)
    centroid_lon = np.empty(number_event_days, dtype=np.float32)
    area_km2 = np.empty(number_event_days, dtype=np.float32)
    summary = []
    event_day_index = 0

    for event_index, event in enumerate(events):
        event_id = event_index + 1
        event_areas = []
        for component in event:
            t = component["time_index"]
            rows = component["rows"]
            cols = component["cols"]
            binary_label[event_day_index, rows, cols] = 1
            event_anomaly[event_day_index, rows, cols] = anomaly[t, rows, cols]
            event_day_event_id[event_day_index] = event_id
            event_day_ordinal[event_day_index] = ordinal[t]
            event_day_date[event_day_index] = date_string[t]
            centroid_lat[event_day_index] = component["centroid_lat"]
            centroid_lon[event_day_index] = component["centroid_lon"]
            area_km2[event_day_index] = component["area_km2"]
            event_areas.append(component["area_km2"])
            event_day_index += 1
        first = event[0]["time_index"]
        last = event[-1]["time_index"]
        summary.append({
            "event_id": event_id,
            "start_date": date_string[first],
            "end_date": date_string[last],
            "duration_days": len(event),
            "mean_area_km2": np.mean(event_areas),
            "maximum_area_km2": np.max(event_areas),
        })

    os.makedirs(output_dir, exist_ok=True)
    stem = (
        event_type + "_" + source_name + "_events_" + season_name
        + "_" + str(start_year) + "_" + str(end_year)
    )
    npz_file = output_dir + "/" + stem + ".npz"
    csv_file = output_dir + "/" + stem.replace("_events_", "_event_summary_") + ".csv"
    np.savez_compressed(
        npz_file,
        event_id=np.arange(1, len(events) + 1, dtype=np.int32),
        event_day_event_id=event_day_event_id,
        event_day_ordinal=event_day_ordinal,
        event_day_date=event_day_date,
        centroid_lat=centroid_lat,
        centroid_lon=centroid_lon,
        area_km2=area_km2,
        binary_label=binary_label,
        temperature_anomaly=event_anomaly,
        lat=lat.astype(np.float32),
        lon=lon.astype(np.float32),
        region_mask=region_mask.astype(np.uint8),
        calendar_day=(month[years == start_year] * 100 + day[years == start_year]).astype(np.int16),
        calendar_day_mean=daily_mean,
        calendar_day_p90=daily_p90,
    )
    pd.DataFrame(summary).to_csv(csv_file, index=False)
    print(event_type + ": " + str(len(events)) + " events, " + str(number_event_days) + " event-days")
    print("Saved:", npz_file, flush=True)
