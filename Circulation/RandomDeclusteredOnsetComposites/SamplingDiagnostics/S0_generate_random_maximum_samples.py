#!/usr/bin/env python3
"""Generate 200 random maximum-cardinality onset subsets with 20-day spacing."""

from pathlib import Path
from random_decluster_core import read_onsets, generate_repetitions, save_selection


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "Outputs"
OUTPUT.mkdir(parents=True, exist_ok=True)
CASES = [
    ("observations", "North Pacific", False,
     "./NP_to_CONUS_OnsetProbability/Inputs/focusHW_area20pct_sample_dates.csv"),
    ("observations", "CONUS", False,
     "./NP_to_CONUS_OnsetProbability/Inputs/focusHW_area20pct_sample_dates.csv"),
    ("LENS_coupled", "North Pacific", True,
     "./Circulation/LENS/Outputs/coupled/LENS_coupled_focusHW_sample_dates.csv"),
    ("LENS_coupled", "CONUS", True,
     "./Circulation/LENS/Outputs/coupled/LENS_coupled_focusHW_sample_dates.csv"),
    ("LENS_fixed", "CONUS", True,
     "./Circulation/LENS/Outputs/fixed/LENS_fixed_focusHW_sample_dates.csv"),
]
for source, region, ordinal, sample_file in CASES:
    times, years, dates = read_onsets(sample_file, region, ordinal)
    masks, weights = generate_repetitions(times, years)
    tag = source + "_" + region.replace(" ", "_")
    path = OUTPUT / f"{tag}_random_maximum_20day_onsets.npz"
    save_selection(path, times, years, dates, masks, weights)
    print(tag, "original=", len(times), "maximum=", int(masks[0].sum()), "saved=", path)
