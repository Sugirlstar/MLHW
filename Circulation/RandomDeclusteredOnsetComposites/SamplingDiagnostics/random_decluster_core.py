"""Shared random maximum-cardinality 20-day declustering utilities."""

from pathlib import Path
import csv
import numpy as np


NUMBER_REPETITIONS = 200
MINIMUM_ONSET_SPACING_DAYS = 20
RANDOM_SEED = 42


def read_onsets(path, region, use_ordinal):
    with Path(path).open(newline="") as handle:
        rows = [
            row for row in csv.DictReader(handle)
            if row["region"] == region and row["sample_type"] == "onset_only"
        ]
    rows.sort(key=lambda row: int(row["ordinal"]) if use_ordinal else row["date"])
    years = np.array([int(row["date"].split("-")[0]) for row in rows], dtype=np.int32)
    if use_ordinal:
        times = np.array([int(row["ordinal"]) for row in rows], dtype=np.int64)
    else:
        times = np.array([np.datetime64(row["date"], "D").astype(np.int64) for row in rows])
    dates = np.array([row["date"] for row in rows])
    return times, years, dates


def random_maximum_subset(sorted_times, rng, spacing=MINIMUM_ONSET_SPACING_DAYS):
    """Randomly choose among DP-optimal subsets with pairwise spacing >= spacing."""
    n = len(sorted_times)
    next_index = np.searchsorted(sorted_times, sorted_times + spacing, side="left")
    best = np.zeros(n + 1, dtype=np.int32)
    for index in range(n - 1, -1, -1):
        best[index] = max(best[index + 1], 1 + best[next_index[index]])
    chosen = []
    index = 0
    while index < n:
        take = 1 + best[next_index[index]]
        skip = best[index + 1]
        if take > skip or (take == skip and rng.random() < 0.5):
            chosen.append(index)
            index = next_index[index]
        else:
            index += 1
    return np.array(chosen, dtype=np.int32)


def generate_repetitions(times, years, repetitions=NUMBER_REPETITIONS, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    masks = np.zeros((repetitions, len(times)), dtype=np.uint8)
    unique_years = np.unique(years)
    for repetition in range(repetitions):
        for year in unique_years:
            global_indices = np.where(years == year)[0]
            local = random_maximum_subset(times[global_indices], rng)
            masks[repetition, global_indices[local]] = 1
    sizes = masks.sum(axis=1)
    if not np.all(sizes == sizes[0]):
        raise RuntimeError("Maximum subset size changed across repetitions")
    return masks, masks.mean(axis=0).astype(np.float32)


def save_selection(path, times, years, dates, masks, weights):
    np.savez_compressed(
        path, onset_time=times, onset_year=years, onset_date=dates,
        selected_mask=masks, selection_probability=weights,
        sample_size_per_repetition=masks.sum(axis=1).astype(np.int32),
        repetitions=np.int32(masks.shape[0]),
        minimum_spacing_days=np.int16(MINIMUM_ONSET_SPACING_DAYS),
        random_seed=np.int64(RANDOM_SEED),
    )


def weighted_composite_and_cluster_significance(values, weights, years, critical_t):
    """Weighted mean and year-cluster-robust two-sided 5% significance mask."""
    valid = np.isfinite(values)
    expanded_weights = weights.reshape((-1,) + (1,) * (values.ndim - 1))
    denominator = np.sum(expanded_weights * valid, axis=0)
    numerator = np.nansum(values * expanded_weights, axis=0)
    mean = np.divide(
        numerator, denominator, out=np.full_like(numerator, np.nan, dtype=np.float64),
        where=denominator > 0,
    )
    scores = []
    for year in np.unique(years):
        selected = years == year
        residual = np.where(valid[selected], values[selected] - mean, 0.0)
        scores.append(np.sum(residual * expanded_weights[selected], axis=0))
    scores = np.asarray(scores)
    number_clusters = len(scores)
    standard_error = np.sqrt(
        number_clusters / (number_clusters - 1) * np.sum(scores ** 2, axis=0)
    ) / denominator
    t_value = np.divide(
        mean, standard_error,
        out=np.zeros_like(mean, dtype=np.float64), where=standard_error > 0,
    )
    significant = (np.abs(t_value) >= critical_t) & np.isfinite(mean)
    return mean.astype(np.float32), significant, t_value.astype(np.float32)

