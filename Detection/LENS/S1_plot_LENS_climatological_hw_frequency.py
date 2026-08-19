#!/usr/bin/env python3

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature


# Parameters
task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
input_dir = "./Detection/LENS/Outputs"
figure_dir = "./Detection/LENS/Figures"
number_season_days = (2200 - 402 + 1) * 92
dpi = 250

cases = [
    ("MHW_NorthPacific_LENS_SST_coupled_events_JJA_402_2200.npz", "LENS coupled MHW", [130, 235, 20, 65]),
    ("LHW_CONUS_LENS_TREFHT_coupled_events_JJA_402_2200.npz", "LENS coupled LHW", [235, 290, 24, 50]),
    ("LHW_CONUS_LENS_TREFHT_fixed_events_JJA_402_2200.npz", "LENS fixed-SST LHW", [235, 290, 24, 50]),
]

filename, title, extent = cases[task_id]
data = np.load(input_dir + "/" + filename)
frequency = data["binary_label"].sum(axis=0) / number_season_days * 100

os.makedirs(figure_dir, exist_ok=True)
fig = plt.figure(figsize=(10, 5.5))
ax = plt.axes(projection=ccrs.PlateCarree(central_longitude=180))
levels = np.linspace(0, max(0.1, np.nanpercentile(frequency, 99)), 16)
shading = ax.contourf(
    data["lon"], data["lat"], frequency, levels=levels,
    cmap="YlOrRd", extend="max", transform=ccrs.PlateCarree(),
)
ax.coastlines(color="0.35", linewidth=0.7)
ax.add_feature(cfeature.BORDERS, edgecolor="0.45", linewidth=0.4)
ax.add_feature(cfeature.STATES, edgecolor="0.55", linewidth=0.25)
ax.set_extent(extent, crs=ccrs.PlateCarree())
gridlines = ax.gridlines(draw_labels=True, linewidth=0.3, color="gray", alpha=0.5, linestyle="--")
gridlines.top_labels = False
gridlines.right_labels = False
plt.colorbar(shading, ax=ax, label="JJA HW occurrence frequency (%)", pad=0.04)
ax.set_title(title + " climatological occurrence frequency (0402-2200)")
output_file = figure_dir + "/" + filename.replace("_events_JJA_402_2200.npz", "_climatological_frequency.png")
fig.savefig(output_file, dpi=dpi, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("Saved:", output_file, flush=True)
