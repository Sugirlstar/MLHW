#!/usr/bin/env python3
"""Year-block bootstrap robustness test for JJA lag-0 event-only MCA Mode 1."""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from sklearn.utils.extmath import randomized_svd


# =============================================================================
# Parameters
# =============================================================================

input_dir = "./MCA"
field_file = input_dir + "/HW_Tanom_fields_JJA_1982_2021.npz"
reference_file = input_dir + "/MCA_NP_CONUS_lag00days.npz"

output_dir = input_dir + "/Robustness"
figure_dir = "./MCA/Figures/Robustness"

start_year = 1982
end_year = 2021
days_per_year = 92
number_bootstrap = 1000
number_modes = 2
random_seed = 42
svd_iterations = 7
dpi = 300


def spatial_correlation(x, y):
    return np.corrcoef(x, y)[0, 1]


os.makedirs(output_dir, exist_ok=True)
os.makedirs(figure_dir, exist_ok=True)

print("Reading lag-0 fields and reference MCA", flush=True)
field_data = np.load(field_file)
reference = np.load(reference_file)

dates = pd.DatetimeIndex(field_data["dates"])
np_field = field_data["np_tanom"].astype(np.float32)
conus_field = field_data["conus_tanom"].astype(np.float32)
np_lat = field_data["np_lat"].astype(np.float32)
np_lon = field_data["np_lon"].astype(np.float32)
conus_lat = field_data["conus_lat"].astype(np.float32)
conus_lon = field_data["conus_lon"].astype(np.float32)
np_mask = field_data["np_mask"].astype(bool)
conus_mask = field_data["conus_mask"].astype(bool)

years = np.arange(start_year, end_year + 1)
if len(years) * days_per_year != len(dates):
    raise ValueError("The JJA date axis is not 40 complete 92-day year blocks")

for year in years:
    if np.sum(dates.year == year) != days_per_year:
        raise ValueError(str(year) + " does not contain 92 JJA days")

np_weights_2d = np.broadcast_to(
    np.sqrt(np.cos(np.deg2rad(np_lat)))[:, None], np_mask.shape
)
conus_weights_2d = np.broadcast_to(
    np.sqrt(np.cos(np.deg2rad(conus_lat)))[:, None], conus_mask.shape
)
np_weights = np_weights_2d[np_mask].astype(np.float32)
conus_weights = conus_weights_2d[conus_mask].astype(np.float32)

np_vector_by_year = np_field[:, np_mask].reshape(
    len(years), days_per_year, np_mask.sum()
)
conus_vector_by_year = conus_field[:, conus_mask].reshape(
    len(years), days_per_year, conus_mask.sum()
)

# Apply the latitude weights once.  A bootstrap sample only changes how many
# times each complete year enters the covariance, so cache each year's sums
# and cross-products instead of repeating the same large matrix multiplication.
np_vector_by_year = np_vector_by_year * np_weights[None, None, :]
conus_vector_by_year = conus_vector_by_year * conus_weights[None, None, :]
np_sum_by_year = np_vector_by_year.sum(axis=1, dtype=np.float64)
conus_sum_by_year = conus_vector_by_year.sum(axis=1, dtype=np.float64)
cross_sum_by_year = np.empty(
    (len(years), np_mask.sum(), conus_mask.sum()), dtype=np.float32
)
print("Caching the 40 annual cross-products", flush=True)
for year_index in range(len(years)):
    cross_sum_by_year[year_index] = (
        np_vector_by_year[year_index].T @ conus_vector_by_year[year_index]
    )

reference_np = reference["np_patterns"][0][np_mask].astype(np.float32)
reference_conus = reference["conus_patterns"][0][conus_mask].astype(np.float32)
reference_singular_value = float(reference["singular_values"][0])
reference_scf = float(reference["squared_covariance_fraction"][0])
reference_coefficient_correlation = float(reference["coefficient_correlation"][0])

rng = np.random.default_rng(random_seed)
sampled_year_index = np.empty((number_bootstrap, len(years)), dtype=np.int16)
singular_values = np.empty((number_bootstrap, number_modes), dtype=np.float32)
mode1_scf = np.empty(number_bootstrap, dtype=np.float32)
mode1_coefficient_correlation = np.empty(number_bootstrap, dtype=np.float32)
np_pattern_correlation = np.empty(number_bootstrap, dtype=np.float32)
conus_pattern_correlation = np.empty(number_bootstrap, dtype=np.float32)
np_mode1_patterns = np.empty((number_bootstrap, np_mask.sum()), dtype=np.float32)
conus_mode1_patterns = np.empty(
    (number_bootstrap, conus_mask.sum()), dtype=np.float32
)

print("Running", number_bootstrap, "year-block bootstrap samples", flush=True)
for bootstrap in range(number_bootstrap):
    sampled = rng.integers(0, len(years), size=len(years))
    sampled_year_index[bootstrap] = sampled
    year_counts = np.bincount(sampled, minlength=len(years)).astype(np.float32)
    sample_size = len(sampled) * days_per_year
    np_mean = (year_counts @ np_sum_by_year) / sample_size
    conus_mean = (year_counts @ conus_sum_by_year) / sample_size
    cross_sum = np.tensordot(year_counts, cross_sum_by_year, axes=(0, 0))
    cross_covariance = (
        cross_sum - sample_size * np.outer(np_mean, conus_mean)
    ) / (sample_size - 1)
    u, s, vt = randomized_svd(
        cross_covariance,
        n_components=number_modes,
        n_iter=svd_iterations,
        random_state=random_seed + bootstrap,
    )
    v = vt.T

    np_pattern = u[:, 0] / np_weights
    conus_pattern = v[:, 0] / conus_weights

    # Align the arbitrary SVD sign to the original lag-0 NP Mode 1.
    if np.dot(np_pattern, reference_np) < 0:
        np_pattern *= -1
        conus_pattern *= -1
        u[:, 0] *= -1
        v[:, 0] *= -1

    np_coefficients = np_vector_by_year[sampled].reshape(
        sample_size, np_mask.sum()
    ) @ u[:, 0]
    conus_coefficients = conus_vector_by_year[sampled].reshape(
        sample_size, conus_mask.sum()
    ) @ v[:, 0]

    singular_values[bootstrap] = s
    mode1_scf[bootstrap] = s[0] ** 2 / np.sum(
        cross_covariance**2, dtype=np.float64
    )
    mode1_coefficient_correlation[bootstrap] = np.corrcoef(
        np_coefficients, conus_coefficients
    )[0, 1]
    np_pattern_correlation[bootstrap] = spatial_correlation(
        np_pattern, reference_np
    )
    conus_pattern_correlation[bootstrap] = spatial_correlation(
        conus_pattern, reference_conus
    )
    np_mode1_patterns[bootstrap] = np_pattern
    conus_mode1_patterns[bootstrap] = conus_pattern

    if (bootstrap + 1) % 50 == 0:
        print("Completed", bootstrap + 1, "/", number_bootstrap, flush=True)


np_pattern_mean = np.mean(np_mode1_patterns, axis=0)
conus_pattern_mean = np.mean(conus_mode1_patterns, axis=0)
np_pattern_low, np_pattern_high = np.percentile(
    np_mode1_patterns, [2.5, 97.5], axis=0
)
conus_pattern_low, conus_pattern_high = np.percentile(
    conus_mode1_patterns, [2.5, 97.5], axis=0
)
np_sign_agreement = np.mean(
    np.sign(np_mode1_patterns) == np.sign(reference_np)[None, :], axis=0
)
conus_sign_agreement = np.mean(
    np.sign(conus_mode1_patterns) == np.sign(reference_conus)[None, :], axis=0
)

output_file = output_dir + "/JJA_lag0_Mode1_year_block_bootstrap_1000.npz"
np.savez_compressed(
    output_file,
    years=years,
    sampled_year_index=sampled_year_index,
    singular_values=singular_values,
    mode1_scf=mode1_scf,
    mode1_coefficient_correlation=mode1_coefficient_correlation,
    np_pattern_correlation=np_pattern_correlation,
    conus_pattern_correlation=conus_pattern_correlation,
    np_mode1_patterns=np_mode1_patterns,
    conus_mode1_patterns=conus_mode1_patterns,
    np_pattern_mean=np_pattern_mean,
    conus_pattern_mean=conus_pattern_mean,
    np_pattern_low=np_pattern_low,
    np_pattern_high=np_pattern_high,
    conus_pattern_low=conus_pattern_low,
    conus_pattern_high=conus_pattern_high,
    np_sign_agreement=np_sign_agreement,
    conus_sign_agreement=conus_sign_agreement,
    reference_singular_value=reference_singular_value,
    reference_scf=reference_scf,
    reference_coefficient_correlation=reference_coefficient_correlation,
    reference_np_pattern=reference_np,
    reference_conus_pattern=reference_conus,
    np_lat=np_lat,
    np_lon=np_lon,
    np_mask=np_mask.astype(np.uint8),
    conus_lat=conus_lat,
    conus_lon=conus_lon,
    conus_mask=conus_mask.astype(np.uint8),
)

summary = pd.DataFrame(
    {
        "statistic": [
            "singular_value", "scf", "coefficient_correlation",
            "np_pattern_correlation", "conus_pattern_correlation",
            "singular_value_ratio_mode1_mode2",
        ],
        "reference": [
            reference_singular_value,
            reference_scf,
            reference_coefficient_correlation,
            1.0,
            1.0,
            float(reference["singular_values"][0] / reference["singular_values"][1]),
        ],
        "bootstrap_mean": [
            singular_values[:, 0].mean(),
            mode1_scf.mean(),
            mode1_coefficient_correlation.mean(),
            np_pattern_correlation.mean(),
            conus_pattern_correlation.mean(),
            np.mean(singular_values[:, 0] / singular_values[:, 1]),
        ],
        "bootstrap_p2_5": [
            np.percentile(singular_values[:, 0], 2.5),
            np.percentile(mode1_scf, 2.5),
            np.percentile(mode1_coefficient_correlation, 2.5),
            np.percentile(np_pattern_correlation, 2.5),
            np.percentile(conus_pattern_correlation, 2.5),
            np.percentile(singular_values[:, 0] / singular_values[:, 1], 2.5),
        ],
        "bootstrap_p97_5": [
            np.percentile(singular_values[:, 0], 97.5),
            np.percentile(mode1_scf, 97.5),
            np.percentile(mode1_coefficient_correlation, 97.5),
            np.percentile(np_pattern_correlation, 97.5),
            np.percentile(conus_pattern_correlation, 97.5),
            np.percentile(singular_values[:, 0] / singular_values[:, 1], 97.5),
        ],
    }
)
summary_file = output_dir + "/JJA_lag0_Mode1_year_block_bootstrap_1000_summary.csv"
summary.to_csv(summary_file, index=False)


# =============================================================================
# Summary figures
# =============================================================================

fig, axes = plt.subplots(2, 2, figsize=(11, 8))
distributions = [
    (singular_values[:, 0], reference_singular_value, "Mode 1 singular value"),
    (mode1_scf, reference_scf, "Mode 1 SCF"),
    (
        mode1_coefficient_correlation,
        reference_coefficient_correlation,
        "Mode 1 coefficient correlation",
    ),
    (
        np_pattern_correlation,
        1.0,
        "Pattern correlation with reference",
    ),
]
for ax, (values, reference_value, title) in zip(axes.ravel(), distributions):
    ax.hist(values, bins=35, color="steelblue", edgecolor="white")
    ax.axvline(reference_value, color="darkred", linewidth=2, label="Original")
    ax.axvline(np.percentile(values, 2.5), color="black", linestyle="--")
    ax.axvline(np.percentile(values, 97.5), color="black", linestyle="--")
    ax.set_title(title)
    ax.legend(frameon=False)
fig.suptitle("JJA lag-0 Mode 1: 1000-sample year-block bootstrap", fontsize=15)
fig.tight_layout()
distribution_figure = figure_dir + "/JJA_lag0_Mode1_bootstrap_distributions.png"
fig.savefig(distribution_figure, dpi=dpi, bbox_inches="tight", facecolor="white")
plt.close(fig)

np_agreement_map = np.full(np_mask.shape, np.nan, dtype=np.float32)
conus_agreement_map = np.full(conus_mask.shape, np.nan, dtype=np.float32)
np_agreement_map[np_mask] = np_sign_agreement
conus_agreement_map[conus_mask] = conus_sign_agreement

fig = plt.figure(figsize=(14, 5.2))
ax1 = fig.add_subplot(1, 2, 1, projection=ccrs.PlateCarree(central_longitude=180))
ax2 = fig.add_subplot(1, 2, 2, projection=ccrs.PlateCarree())
mesh1 = ax1.pcolormesh(
    np_lon, np_lat, np_agreement_map, vmin=0.5, vmax=1.0,
    cmap="YlGnBu", shading="nearest", transform=ccrs.PlateCarree(),
)
mesh2 = ax2.pcolormesh(
    conus_lon, conus_lat, conus_agreement_map, vmin=0.5, vmax=1.0,
    cmap="YlGnBu", shading="nearest", transform=ccrs.PlateCarree(),
)
ax1.set_extent([130, 235, 20, 65], crs=ccrs.PlateCarree())
ax2.set_extent([-125, -70, 24, 50], crs=ccrs.PlateCarree())
for ax in [ax1, ax2]:
    ax.coastlines(linewidth=0.7)
    ax.add_feature(cfeature.BORDERS, linewidth=0.5)
ax2.add_feature(cfeature.STATES, linewidth=0.4)
ax1.set_title("North Pacific Mode 1 sign agreement")
ax2.set_title("CONUS Mode 1 sign agreement")
colorbar = fig.colorbar(
    mesh2, ax=[ax1, ax2], orientation="horizontal", pad=0.09,
    fraction=0.07, aspect=35,
)
colorbar.set_label("Fraction of bootstrap patterns matching reference sign")
stability_figure = figure_dir + "/JJA_lag0_Mode1_bootstrap_pattern_stability.png"
fig.savefig(stability_figure, dpi=dpi, bbox_inches="tight", facecolor="white")
plt.close(fig)

print(summary.to_string(index=False), flush=True)
print("Saved:", output_file)
print("Saved:", summary_file)
print("Saved:", distribution_figure)
print("Saved:", stability_figure)
