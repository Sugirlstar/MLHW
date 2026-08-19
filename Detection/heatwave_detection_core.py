"""Shared heatwave detection used by the JJA and MJJAS scripts."""

import os
import numpy as np
import pandas as pd
import xarray as xr
import regionmask
from scipy.ndimage import label


earth_radius_km = 6371.0


def prepare_field(input_file, var_name, months, start_year, end_year, percentile):
    print("Reading:", input_file, flush=True)
    dataset = xr.open_dataset(input_file)
    if "time" not in dataset.coords and "valid_time" in dataset.coords:
        dataset = dataset.rename({"valid_time": "time"})
    temperature = dataset[var_name]
    keep = (
        temperature.time.dt.month.isin(months)
        & (temperature.time.dt.year >= start_year)
        & (temperature.time.dt.year <= end_year)
    )
    temperature = temperature.where(keep, drop=True)
    temperature = temperature.transpose("time", "lat", "lon").load()
    dataset.close()

    dates = pd.DatetimeIndex(temperature.time.values).normalize()
    lat = temperature.lat.values
    lon = temperature.lon.values
    values = temperature.values.astype(np.float32)

    years = np.arange(start_year, end_year + 1)
    days_per_season = sum(dates.year == start_year)
    values_by_year = []

    for year in years:
        year_values = values[dates.year == year]
        if year_values.shape[0] != days_per_season:
            raise ValueError(
                str(year) + " has " + str(year_values.shape[0])
                + " seasonal days; expected " + str(days_per_season)
            )
        values_by_year.append(year_values)

    values_by_year = np.stack(values_by_year, axis=0)
    daily_mean = np.nanmean(values_by_year, axis=0).astype(np.float32)
    daily_p90 = np.nanpercentile(values_by_year, percentile, axis=0).astype(np.float32)
    anomaly = (values_by_year - daily_mean[None, :, :, :]).astype(np.float32)
    exceedance = values_by_year > daily_p90[None, :, :, :]

    calendar_day = np.unique((dates.month * 100 + dates.day).to_numpy())
    anomaly = anomaly.reshape((-1, len(lat), len(lon)))
    exceedance = exceedance.reshape((-1, len(lat), len(lon)))

    return dates, lat, lon, anomaly, exceedance, calendar_day, daily_mean, daily_p90


def detect_events(
    exceedance, region_mask, dates, lat, lon,
    min_area_km2, max_centroid_shift_deg, min_duration_days,
):
    dlat = abs(np.median(np.diff(lat)))
    dlon = abs(np.median(np.diff(lon)))
    lat_south = np.maximum(-90, lat - dlat / 2)
    lat_north = np.minimum(90, lat + dlat / 2)
    area_by_lat = (
        earth_radius_km**2
        * np.deg2rad(dlon)
        * (np.sin(np.deg2rad(lat_north)) - np.sin(np.deg2rad(lat_south)))
    )
    grid_area = np.broadcast_to(area_by_lat[:, None], region_mask.shape)

    components_by_day = []
    for t in range(len(dates)):
        component_label, number = label(
            exceedance[t] & region_mask,
            structure=np.ones((3, 3), dtype=np.uint8),
        )
        daily_components = []

        for component_id in range(1, number + 1):
            rows, cols = np.where(component_label == component_id)
            weights = grid_area[rows, cols]
            area = weights.sum()

            if area > min_area_km2:
                daily_components.append(
                    {
                        "time_index": t,
                        "rows": rows,
                        "cols": cols,
                        "area_km2": float(area),
                        "centroid_lat": float(np.average(lat[rows], weights=weights)),
                        "centroid_lon": float(np.average(lon[cols], weights=weights)),
                    }
                )
        components_by_day.append(daily_components)

    active_tracks = []
    completed_tracks = []
    previous_date = None

    for date, daily_components in zip(dates, components_by_day):
        if previous_date is not None and (date - previous_date).days != 1:
            completed_tracks.extend(active_tracks)
            active_tracks = []

        possible_matches = []
        for track_index, track in enumerate(active_tracks):
            old = track[-1]
            for component_index, new in enumerate(daily_components):
                delta_lat = abs(new["centroid_lat"] - old["centroid_lat"])
                delta_lon = abs(new["centroid_lon"] - old["centroid_lon"])
                if (
                    delta_lat <= max_centroid_shift_deg
                    and delta_lon <= max_centroid_shift_deg
                ):
                    possible_matches.append(
                        (np.hypot(delta_lat, delta_lon), track_index, component_index)
                    )

        used_tracks = set()
        used_components = set()
        matched_component = {}
        for distance, track_index, component_index in sorted(possible_matches):
            if track_index in used_tracks or component_index in used_components:
                continue
            used_tracks.add(track_index)
            used_components.add(component_index)
            matched_component[track_index] = component_index

        next_active_tracks = []
        for track_index, track in enumerate(active_tracks):
            if track_index in matched_component:
                track.append(daily_components[matched_component[track_index]])
                next_active_tracks.append(track)
            else:
                completed_tracks.append(track)

        for component_index, component in enumerate(daily_components):
            if component_index not in used_components:
                next_active_tracks.append([component])

        active_tracks = next_active_tracks
        previous_date = date

    completed_tracks.extend(active_tracks)
    events = [track for track in completed_tracks if len(track) >= min_duration_days]
    events.sort(key=lambda track: track[0]["time_index"])
    return events


def save_events(
    output_dir, event_type, source_name, season_name, start_year, end_year,
    events, dates, lat, lon, region_mask, anomaly, calendar_day,
    daily_mean, daily_p90,
):
    number_events = len(events)
    number_event_days = sum(len(event) for event in events)
    binary_label = np.zeros((number_event_days, len(lat), len(lon)), dtype=np.uint8)
    event_anomaly = np.full(
        (number_event_days, len(lat), len(lon)), np.nan, dtype=np.float32
    )

    event_start_date = np.empty(number_events, dtype="datetime64[ns]")
    event_end_date = np.empty(number_events, dtype="datetime64[ns]")
    event_duration = np.empty(number_events, dtype=np.int16)
    event_day_event_id = np.empty(number_event_days, dtype=np.int32)
    event_day_date = np.empty(number_event_days, dtype="datetime64[ns]")
    centroid_lat = np.empty(number_event_days, dtype=np.float32)
    centroid_lon = np.empty(number_event_days, dtype=np.float32)
    area_km2 = np.empty(number_event_days, dtype=np.float32)
    covered_grid_cells = np.empty(number_event_days, dtype=np.int32)

    summary = []
    event_day_index = 0
    for event_index, event in enumerate(events):
        event_id = event_index + 1
        start_date = dates[event[0]["time_index"]]
        end_date = dates[event[-1]["time_index"]]
        event_start_date[event_index] = start_date.to_datetime64()
        event_end_date[event_index] = end_date.to_datetime64()
        event_duration[event_index] = len(event)
        event_areas = []

        for component in event:
            t = component["time_index"]
            rows = component["rows"]
            cols = component["cols"]
            binary_label[event_day_index, rows, cols] = 1
            event_anomaly[event_day_index, rows, cols] = anomaly[t, rows, cols]
            event_day_event_id[event_day_index] = event_id
            event_day_date[event_day_index] = dates[t].to_datetime64()
            centroid_lat[event_day_index] = component["centroid_lat"]
            centroid_lon[event_day_index] = component["centroid_lon"]
            area_km2[event_day_index] = component["area_km2"]
            covered_grid_cells[event_day_index] = len(rows)
            event_areas.append(component["area_km2"])
            event_day_index += 1

        summary.append(
            {
                "event_id": event_id,
                "start_date": start_date.strftime("%Y-%m-%d"),
                "end_date": end_date.strftime("%Y-%m-%d"),
                "duration_days": len(event),
                "mean_area_km2": np.mean(event_areas),
                "maximum_area_km2": np.max(event_areas),
            }
        )

    stem = (
        event_type + "_" + source_name + "_events_" + season_name
        + "_" + str(start_year) + "_" + str(end_year)
    )
    npz_file = os.path.join(output_dir, stem + ".npz")
    csv_file = os.path.join(output_dir, stem.replace("_events_", "_event_summary_") + ".csv")

    np.savez_compressed(
        npz_file,
        event_id=np.arange(1, number_events + 1, dtype=np.int32),
        event_start_date=event_start_date,
        event_end_date=event_end_date,
        event_duration_days=event_duration,
        event_day_event_id=event_day_event_id,
        event_day_date=event_day_date,
        centroid_lat=centroid_lat,
        centroid_lon=centroid_lon,
        area_km2=area_km2,
        covered_grid_cells=covered_grid_cells,
        binary_label=binary_label,
        temperature_anomaly=event_anomaly,
        lat=lat.astype(np.float32),
        lon=lon.astype(np.float32),
        region_mask=region_mask.astype(np.uint8),
        calendar_day=calendar_day.astype(np.int16),
        calendar_day_mean=daily_mean.astype(np.float32),
        calendar_day_p90=daily_p90.astype(np.float32),
    )
    pd.DataFrame(summary).to_csv(csv_file, index=False)
    print(event_type, ":", number_events, "events,", number_event_days, "event-days")
    print("Saved:", npz_file)
    print("Saved:", csv_file, flush=True)


def run_detection(
    np_input_file, conus_input_file, output_dir,
    np_var_name, conus_var_name, months, season_name,
    start_year, end_year, percentile, min_area_km2,
    max_centroid_shift_deg, min_duration_days,
    mhw_lat_min, mhw_lat_max, mhw_lon_min, mhw_lon_max,
    lhw_lat_min, lhw_lat_max, lhw_lon_min, lhw_lon_max,
):
    os.makedirs(output_dir, exist_ok=True)
    countries = regionmask.defined_regions.natural_earth_v5_0_0.countries_110
    us_number = countries.map_keys("US")

    fields = [
        (
            "MHW_NorthPacific", "OISST", np_input_file, np_var_name,
            mhw_lat_min, mhw_lat_max, mhw_lon_min, mhw_lon_max,
        ),
        (
            "LHW_CONUS", "ERA5_T2m", conus_input_file, conus_var_name,
            lhw_lat_min, lhw_lat_max, lhw_lon_min, lhw_lon_max,
        ),
    ]

    for event_type, source_name, input_file, var_name, lat_min, lat_max, lon_min, lon_max in fields:
        dates, lat_all, lon_all, anomaly_all, exceedance_all, calendar_day, daily_mean, daily_p90 = prepare_field(
            input_file, var_name, months, start_year, end_year, percentile
        )
        country_number = countries.mask(lon_all, lat_all, wrap_lon=180).values
        lon_2d, lat_2d = np.meshgrid(lon_all, lat_all)

        if event_type == "MHW_NorthPacific":
            mask_all = (
                (lat_2d >= lat_min) & (lat_2d <= lat_max)
                & (lon_2d >= lon_min) & (lon_2d < lon_max)
                & np.isnan(country_number)
            )
        else:
            mask_all = (
                (country_number == us_number)
                & (lat_2d >= lat_min) & (lat_2d <= lat_max)
                & (lon_2d >= lon_min) & (lon_2d <= lon_max)
            )

        # Exclude cells with any missing value in the analysis season. This is
        # mainly relevant to OISST coastal/ice cells and keeps every MCA input
        # column finite without treating missing SST as a zero anomaly.
        mask_all &= np.all(np.isfinite(anomaly_all), axis=0)

        rows, cols = np.where(mask_all)
        row_slice = slice(rows.min(), rows.max() + 1)
        col_slice = slice(cols.min(), cols.max() + 1)
        lat = lat_all[row_slice]
        lon = lon_all[col_slice]
        region_mask = mask_all[row_slice, col_slice]
        exceedance = exceedance_all[:, row_slice, col_slice]
        anomaly = anomaly_all[:, row_slice, col_slice]

        print("Detecting", event_type, "on", region_mask.sum(), "grid cells", flush=True)
        events = detect_events(
            exceedance, region_mask, dates, lat, lon,
            min_area_km2, max_centroid_shift_deg, min_duration_days,
        )
        save_events(
            output_dir, event_type, source_name, season_name, start_year, end_year,
            events, dates, lat, lon, region_mask, anomaly, calendar_day,
            daily_mean[:, row_slice, col_slice], daily_p90[:, row_slice, col_slice],
        )
