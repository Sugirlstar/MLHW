#!/bin/bash

set -euo pipefail

ROOT=.
mkdir -p "${ROOT}/Detection/LENS/logs" "${ROOT}/Circulation/LENS/logs" \
    "${ROOT}/Data_preprocess/LENS/logs"

DETECTION_JOB=$(sbatch --parsable "${ROOT}/Detection/LENS/S0_detect_LENS_heatwaves.slurm")
TEMPERATURE_ANOMALY_JOB=$(sbatch --parsable "${ROOT}/Detection/LENS/S2_calculate_LENS_temperature_anomaly.slurm")
CIRCULATION_ANOMALY_JOB=$(sbatch --parsable "${ROOT}/Data_preprocess/LENS/S6_calculate_LENS_Z500_V200_anomaly.slurm")

FREQUENCY_JOB=$(sbatch --parsable --dependency=afterok:${DETECTION_JOB} \
    "${ROOT}/Detection/LENS/S1_plot_LENS_climatological_hw_frequency.slurm")
FOCUS_SAMPLE_JOB=$(sbatch --parsable --dependency=afterok:${DETECTION_JOB} \
    "${ROOT}/Circulation/LENS/S0_select_LENS_focus_HW_onsets.slurm")
SURFACE_COMPOSITE_JOB=$(sbatch --parsable \
    --dependency=afterok:${FOCUS_SAMPLE_JOB}:${CIRCULATION_ANOMALY_JOB}:${TEMPERATURE_ANOMALY_JOB} \
    "${ROOT}/Circulation/LENS/S1_composite_LENS_surfaceT_Z500_lag20to15.slurm")
HOVMOLLER_JOB=$(sbatch --parsable \
    --dependency=afterok:${FOCUS_SAMPLE_JOB}:${CIRCULATION_ANOMALY_JOB}:${TEMPERATURE_ANOMALY_JOB} \
    "${ROOT}/Circulation/LENS/S4_Hovmoller_LENS_TREFHT_SST_Z500.slurm")

echo "Detection array: ${DETECTION_JOB}"
echo "Temperature-anomaly array: ${TEMPERATURE_ANOMALY_JOB}"
echo "Z500/V200-anomaly array: ${CIRCULATION_ANOMALY_JOB}"
echo "Frequency-plot array: ${FREQUENCY_JOB}"
echo "Focus-HW sample array: ${FOCUS_SAMPLE_JOB}"
echo "Surface-composite array: ${SURFACE_COMPOSITE_JOB}"
echo "40N and 35-45N Hovmoller array: ${HOVMOLLER_JOB}"
