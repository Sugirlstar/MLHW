#!/usr/bin/env python3
"""Lagged MCA between North-Pacific MHW and CONUS LHW event-only Tanom."""

import os
import numpy as np
import pandas as pd
from sklearn.utils.extmath import randomized_svd


# =============================================================================
# Parameters: edit this block when the experiment settings change
# =============================================================================

input_dir = "./Detection/Outputs"
output_dir = "./MCA"

np_event_file = input_dir + "/MHW_NorthPacific_OISST_events_JJA_1982_2021.npz"
conus_event_file = input_dir + "/LHW_CONUS_ERA5_T2m_events_JJA_1982_2021.npz"

start_year = 1982
end_year = 2021
months = [6, 7, 8]
lags = np.arange(0, 41, 2)       # CONUS lags NP by 0, 2, ..., 40 days
number_modes = 5
random_seed = 0
svd_iterations = 7


# =============================================================================
# Function used once for North Pacific and once for CONUS
# =============================================================================

def reconstruct_daily_field(event_data, all_dates):
    """Put all event-day Tanom footprints onto one complete JJA time axis."""

    lat = event_data["lat"]
    lon = event_data["lon"]
    field = np.zeros((len(all_dates), len(lat), len(lon)), dtype=np.float32)
    date_to_index = {date: i for i, date in enumerate(all_dates.values)}

    event_dates = event_data["event_day_date"].astype("datetime64[ns]")
    event_anomaly = event_data["temperature_anomaly"]

    for event_day in range(len(event_dates)):
        date = event_dates[event_day]
        time_index = date_to_index[date]
        valid = np.isfinite(event_anomaly[event_day])

        # Different events on the same date are separate connected regions.
        # Put all their footprints into the same daily field without summing.
        if np.any((field[time_index] != 0) & valid):
            raise RuntimeError("Overlapping event footprints found on " + str(date))
        field[time_index][valid] = event_anomaly[event_day][valid]

    return field


# =============================================================================
# Step 1: make the complete 1979-2021 JJA date axis
# =============================================================================

os.makedirs(output_dir, exist_ok=True)

all_dates = []
for year in range(start_year, end_year + 1):
    dates_one_year = pd.date_range(
        str(year) + "-06-01", str(year) + "-08-31", freq="D"
    )
    all_dates.extend(dates_one_year)
all_dates = pd.DatetimeIndex(all_dates)


# =============================================================================
# Step 2: reconstruct event-only 3-D Tanom fields
# =============================================================================

print("Reading event catalogues", flush=True)
np_events = np.load(np_event_file)
conus_events = np.load(conus_event_file)

np_field = reconstruct_daily_field(np_events, all_dates)
conus_field = reconstruct_daily_field(conus_events, all_dates)

np_lat = np_events["lat"].astype(np.float32)
np_lon = np_events["lon"].astype(np.float32)
np_mask = np_events["region_mask"].astype(bool)
conus_lat = conus_events["lat"].astype(np.float32)
conus_lon = conus_events["lon"].astype(np.float32)
conus_mask = conus_events["region_mask"].astype(bool)

field_file = output_dir + "/HW_Tanom_fields_JJA_1982_2021.npz"
np.savez_compressed(
    field_file,
    dates=all_dates.values.astype("datetime64[ns]"),
    np_tanom=np_field,
    np_lat=np_lat,
    np_lon=np_lon,
    np_mask=np_mask.astype(np.uint8),
    conus_tanom=conus_field,
    conus_lat=conus_lat,
    conus_lon=conus_lon,
    conus_mask=conus_mask.astype(np.uint8),
)
print("Saved:", field_file, flush=True)


# =============================================================================
# Step 3: prepare latitude weights and spatial vectors
# =============================================================================

# Only cells inside each analysis mask enter MCA. The square root gives the
# usual area weighting for a covariance calculation on a lon-lat grid.
np_weight_2d = np.sqrt(np.cos(np.deg2rad(np_lat)))[:, None]
np_weight_2d = np.broadcast_to(np_weight_2d, np_mask.shape)
conus_weight_2d = np.sqrt(np.cos(np.deg2rad(conus_lat)))[:, None]
conus_weight_2d = np.broadcast_to(conus_weight_2d, conus_mask.shape)

np_weights = np_weight_2d[np_mask].astype(np.float32)
conus_weights = conus_weight_2d[conus_mask].astype(np.float32)
np_vector_all = np_field[:, np_mask]
conus_vector_all = conus_field[:, conus_mask]

summary_rows = []


# =============================================================================
# Step 4: lagged MCA, NP at t and CONUS at t + lag
# =============================================================================

for lag in lags:
    np_indices = []
    conus_indices = []

    for np_index, np_date in enumerate(all_dates):
        conus_date = np_date + pd.Timedelta(days=int(lag))

        # Both dates must remain inside JJA of the same year.
        if conus_date.year != np_date.year or conus_date.month not in months:
            continue

        conus_index = all_dates.get_indexer([conus_date])[0]
        if conus_index >= 0:
            np_indices.append(np_index)
            conus_indices.append(conus_index)

    np_indices = np.asarray(np_indices, dtype=np.int32)
    conus_indices = np.asarray(conus_indices, dtype=np.int32)
    np_dates = all_dates[np_indices]
    conus_dates = all_dates[conus_indices]

    # Remove the paired-sample mean independently at every spatial point,
    # then apply sqrt(cos(latitude)) weighting.
    x = np_vector_all[np_indices].astype(np.float32, copy=True)
    y = conus_vector_all[conus_indices].astype(np.float32, copy=True)
    x -= x.mean(axis=0, keepdims=True)
    y -= y.mean(axis=0, keepdims=True)
    x *= np_weights[None, :]
    y *= conus_weights[None, :]

    cross_covariance = (x.T @ y) / (len(np_indices) - 1)

    # Only the first five singular triplets are needed. The Frobenius norm of
    # the full cross-covariance matrix gives the denominator for exact SCF.
    u, singular_values, vt = randomized_svd(
        cross_covariance,
        n_components=number_modes,
        n_iter=svd_iterations,
        random_state=random_seed,
    )
    v = vt.T
    total_squared_covariance = np.sum(cross_covariance**2, dtype=np.float64)
    scf = singular_values**2 / total_squared_covariance

    np_coefficients = x @ u
    conus_coefficients = y @ v
    coefficient_correlation = np.empty(number_modes, dtype=np.float32)

    # Fix the arbitrary SVD sign: the largest absolute NP loading is positive.
    for mode in range(number_modes):
        largest = np.argmax(np.abs(u[:, mode]))
        if u[largest, mode] < 0:
            u[:, mode] *= -1
            v[:, mode] *= -1
            np_coefficients[:, mode] *= -1
            conus_coefficients[:, mode] *= -1

        coefficient_correlation[mode] = np.corrcoef(
            np_coefficients[:, mode], conus_coefficients[:, mode]
        )[0, 1]

    # Divide out sqrt(cos(lat)) so saved maps are physical-space patterns.
    np_pattern_vector = (u / np_weights[:, None]).T
    conus_pattern_vector = (v / conus_weights[:, None]).T
    np_patterns = np.full(
        (number_modes, len(np_lat), len(np_lon)), np.nan, dtype=np.float32
    )
    conus_patterns = np.full(
        (number_modes, len(conus_lat), len(conus_lon)), np.nan, dtype=np.float32
    )
    np_patterns[:, np_mask] = np_pattern_vector.astype(np.float32)
    conus_patterns[:, conus_mask] = conus_pattern_vector.astype(np.float32)

    output_file = output_dir + "/MCA_NP_CONUS_lag" + str(lag).zfill(2) + "days.npz"
    np.savez_compressed(
        output_file,
        lag_days=np.int16(lag),
        np_dates=np_dates.values.astype("datetime64[ns]"),
        conus_dates=conus_dates.values.astype("datetime64[ns]"),
        np_patterns=np_patterns,
        conus_patterns=conus_patterns,
        singular_values=singular_values.astype(np.float32),
        squared_covariance_fraction=scf.astype(np.float32),
        np_expansion_coefficients=np_coefficients.astype(np.float32),
        conus_expansion_coefficients=conus_coefficients.astype(np.float32),
        coefficient_correlation=coefficient_correlation,
        np_lat=np_lat,
        np_lon=np_lon,
        np_mask=np_mask.astype(np.uint8),
        conus_lat=conus_lat,
        conus_lon=conus_lon,
        conus_mask=conus_mask.astype(np.uint8),
    )

    for mode in range(number_modes):
        summary_rows.append(
            {
                "lag_days": lag,
                "number_pairs": len(np_indices),
                "mode": mode + 1,
                "singular_value": singular_values[mode],
                "squared_covariance_fraction": scf[mode],
                "coefficient_correlation": coefficient_correlation[mode],
            }
        )

    print(
        "lag", lag,
        "pairs", len(np_indices),
        "SCF first 5", np.round(scf, 4),
        "correlation", np.round(coefficient_correlation, 4),
        flush=True,
    )
    print("Saved:", output_file, flush=True)


summary_file = output_dir + "/MCA_NP_CONUS_summary_lag00_40_interval02.csv"
pd.DataFrame(summary_rows).to_csv(summary_file, index=False)
print("Saved:", summary_file)
print("Done", flush=True)
