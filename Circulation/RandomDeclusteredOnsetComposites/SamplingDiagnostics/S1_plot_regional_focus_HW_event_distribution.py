#!/usr/bin/env python3
"""Plot year-by-JJA-day occurrence matrices for >20% focus-region HW days."""

from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np


ROOT = Path(
    "./Circulation/"
    "RandomDeclusteredOnsetComposites/SamplingDiagnostics"
)
FIGURE_DIR = ROOT / "Figures"
OUTPUT_DIR = ROOT / "Outputs"

SOURCES = [
    {
        "name": "Observations",
        "path": Path("./NP_to_CONUS_OnsetProbability/Inputs/focusHW_area20pct_sample_dates.csv"),
        "year_start": 1982,
        "year_end": 2021,
        "regions": ["North Pacific", "CONUS"],
    },
    {
        "name": "LENS coupled",
        "path": Path("./Circulation/LENS/Outputs/coupled/LENS_coupled_focusHW_sample_dates.csv"),
        "year_start": 402,
        "year_end": 2200,
        "regions": ["North Pacific", "CONUS"],
    },
    {
        "name": "LENS fixed-SST",
        "path": Path("./Circulation/LENS/Outputs/fixed/LENS_fixed_focusHW_sample_dates.csv"),
        "year_start": 402,
        "year_end": 2200,
        "regions": ["CONUS"],
    },
]

JJA_MONTH_START = {6: 0, 7: 30, 8: 61}
NUMBER_JJA_DAYS = 92
COMPOSITE_WINDOW_DAYS = 8


def parse_date(value):
    year, month, day = (int(part) for part in value.split("-"))
    return year, month, day


def jja_day(month, day):
    return JJA_MONTH_START[month] + day - 1


def serial_day(year, month, day):
    """No-leap serial day; sufficient for within-JJA spacing diagnostics."""
    month_start = {6: 151, 7: 181, 8: 212}
    return year * 365 + month_start[month] + day - 1


def read_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def build_case(source, region, rows):
    years = np.arange(source["year_start"], source["year_end"] + 1)
    year_to_index = {int(year): index for index, year in enumerate(years)}
    matrix = np.zeros((NUMBER_JJA_DAYS, len(years)), dtype=np.uint8)

    all_rows = [
        row for row in rows
        if row["region"] == region and row["sample_type"] == "all_days"
    ]
    onset_rows = [
        row for row in rows
        if row["region"] == region and row["sample_type"] == "onset_only"
    ]

    active_serial = set()
    for row in all_rows:
        year, month, day = parse_date(row["date"])
        if year in year_to_index:
            matrix[jja_day(month, day), year_to_index[year]] = 1
            active_serial.add(serial_day(year, month, day))

    onset_records = []
    for row in onset_rows:
        year, month, day = parse_date(row["date"])
        onset_records.append({
            "year": year,
            "month": month,
            "day": day,
            "jja_day": jja_day(month, day),
            "serial": serial_day(year, month, day),
        })
    onset_records.sort(key=lambda item: item["serial"])

    for index, record in enumerate(onset_records):
        previous_gap = None
        if index > 0 and onset_records[index - 1]["year"] == record["year"]:
            previous_gap = record["serial"] - onset_records[index - 1]["serial"]
        next_gap = None
        if index + 1 < len(onset_records) and onset_records[index + 1]["year"] == record["year"]:
            next_gap = onset_records[index + 1]["serial"] - record["serial"]
        record["previous_onset_gap_days"] = previous_gap
        record["next_onset_gap_days"] = next_gap
        record["overlapping_8day_window"] = (
            (previous_gap is not None and previous_gap < COMPOSITE_WINDOW_DAYS)
            or (next_gap is not None and next_gap < COMPOSITE_WINDOW_DAYS)
        )
        record["within_20_days_of_another_onset"] = (
            (previous_gap is not None and previous_gap < 20)
            or (next_gap is not None and next_gap < 20)
        )

    return years, matrix, onset_records


def plot_cases(cases, output, title, figsize):
    fig, axes = plt.subplots(len(cases), 1, figsize=figsize, constrained_layout=True)
    axes = np.atleast_1d(axes)
    cmap = ListedColormap(["white", "#4c78a8"])

    for ax, case in zip(axes, cases):
        years, matrix, onsets = case["years"], case["matrix"], case["onsets"]
        ax.imshow(
            matrix,
            origin="upper",
            aspect="auto",
            interpolation="nearest",
            extent=[years[0] - 0.5, years[-1] + 0.5, NUMBER_JJA_DAYS - 0.5, -0.5],
            cmap=cmap,
            vmin=0,
            vmax=1,
            rasterized=True,
        )
        onset_x = [record["year"] for record in onsets]
        onset_y = [record["jja_day"] for record in onsets]
        marker_size = 18 if len(years) < 100 else 2.5
        ax.scatter(
            onset_x, onset_y, s=marker_size, facecolors="none", edgecolors="#d62728",
            linewidths=0.55, label="Onset day", zorder=3,
        )

        overlap = [record for record in onsets if record["overlapping_8day_window"]]
        ax.scatter(
            [record["year"] for record in overlap],
            [record["jja_day"] for record in overlap],
            s=marker_size * 1.8, color="#ffbf00", marker="x", linewidths=0.7,
            label="Onset within 7 days of another onset", zorder=4,
        )

        within_20_days = [
            record for record in onsets
            if record["within_20_days_of_another_onset"]
        ]
        ax.scatter(
            [record["year"] for record in within_20_days],
            [record["jja_day"] for record in within_20_days],
            s=marker_size * 2.2, facecolors="none", edgecolors="#7b2cbf",
            marker="s", linewidths=0.7, label="Onset within 20 days of another onset", zorder=3,
        )

        ax.set_yticks([0, 30, 61, 91])
        ax.set_yticklabels(["Jun 1", "Jul 1", "Aug 1", "Aug 31"])
        ax.set_ylabel("JJA day")
        ax.set_title(
            f"{case['label']}: active days={int(matrix.sum()):,}, onsets={len(onsets):,}, "
            f"within-8-day onsets={len(overlap):,}, within-20-day onsets={len(within_20_days):,}",
            loc="left", fontsize=10,
        )
        ax.legend(loc="upper left", bbox_to_anchor=(1.002, 1.0), fontsize=8, frameon=False)
    axes[-1].set_xlabel("Year")
    fig.suptitle(title, fontsize=14)
    fig.savefig(output, dpi=250, bbox_inches="tight", facecolor="white")
    plt.close(fig)


FIGURE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

all_cases = []
diagnostic_rows = []
for source in SOURCES:
    rows = read_rows(source["path"])
    for region in source["regions"]:
        years, matrix, onsets = build_case(source, region, rows)
        label = f"{source['name']} — {region} focus-region HW"
        all_cases.append({
            "source": source["name"], "region": region, "label": label,
            "years": years, "matrix": matrix, "onsets": onsets,
        })
        safe_name = (source["name"] + "_" + region).replace(" ", "_").replace("-", "_")
        np.savez_compressed(
            OUTPUT_DIR / f"{safe_name}_focusHW_JJA_year_day_matrix.npz",
            years=years,
            jja_day=np.arange(1, NUMBER_JJA_DAYS + 1),
            regional_focus_hw_binary=matrix,
            onset_year=np.array([record["year"] for record in onsets], dtype=np.int32),
            onset_jja_day=np.array([record["jja_day"] + 1 for record in onsets], dtype=np.int16),
            overlapping_8day_window=np.array(
                [record["overlapping_8day_window"] for record in onsets], dtype=np.uint8
            ),
            within_20_days_of_another_onset=np.array(
                [record["within_20_days_of_another_onset"] for record in onsets],
                dtype=np.uint8,
            ),
        )
        for record in onsets:
            diagnostic_rows.append({
                "source": source["name"],
                "region": region,
                "date": f"{record['year']:04d}-{record['month']:02d}-{record['day']:02d}",
                "previous_onset_gap_days": "" if record["previous_onset_gap_days"] is None else record["previous_onset_gap_days"],
                "next_onset_gap_days": "" if record["next_onset_gap_days"] is None else record["next_onset_gap_days"],
                "overlapping_8day_window": int(record["overlapping_8day_window"]),
                "within_20_days_of_another_onset": int(record["within_20_days_of_another_onset"]),
            })

with (OUTPUT_DIR / "regional_focus_HW_onset_spacing_diagnostics.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(diagnostic_rows[0]))
    writer.writeheader()
    writer.writerows(diagnostic_rows)

observed_cases = [case for case in all_cases if case["source"] == "Observations"]
lens_cases = [case for case in all_cases if case["source"] != "Observations"]
plot_cases(
    observed_cases,
    FIGURE_DIR / "observed_regional_focus_HW_year_by_JJA_day_distribution.png",
    "Observed >20% focus-region HW occurrence and onset distribution",
    (15, 8),
)
plot_cases(
    lens_cases,
    FIGURE_DIR / "LENS_regional_focus_HW_year_by_JJA_day_distribution.png",
    "LENS >20% focus-region HW occurrence and onset distribution",
    (20, 11),
)

for case in all_cases:
    overlap_count = sum(record["overlapping_8day_window"] for record in case["onsets"])
    within_20_count = sum(
        record["within_20_days_of_another_onset"] for record in case["onsets"]
    )
    print(
        f"{case['label']}: active={int(case['matrix'].sum())}, onsets={len(case['onsets'])}, "
        f"within-8-days={overlap_count}, within-20-days={within_20_count}",
        flush=True,
    )
print("Saved figures to:", FIGURE_DIR, flush=True)
print("Saved diagnostics to:", OUTPUT_DIR, flush=True)
