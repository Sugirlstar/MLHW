#!/usr/bin/env python3

import os
from urllib.request import build_opener
from concurrent.futures import ThreadPoolExecutor, as_completed


# Parameters
output_dir = "/depot/wanglei/data/LENS/FixSST_Outputs"
max_workers = 8

base_url = (
    "https://osdf-director.osg-htc.org/ncar/gdex/d651027/"
    "cesmLE/CESM-CAM5-BGC-LE/atm/proc/tseries/daily/TREFHT/"
)
prefix = "f.e11.F1850C5CN.f09_f09.001.cam.h1.TREFHT."
time_ranges = [
    "04000101-04991231",
    "05000101-05991231",
    "06000101-06991231",
    "07000101-07991231",
    "08000101-08991231",
    "09000101-09991231",
    "10000101-10991231",
    "11000101-11991231",
    "12000101-12991231",
    "13000101-13991231",
    "14000101-14991231",
    "15000101-15991231",
    "16000101-16991231",
    "17000101-17991231",
    "18000101-18991231",
    "19000101-19991231",
    "20000101-20991231",
    "21000101-21991231",
    "22000101-22991231",
]


os.makedirs(output_dir, exist_ok=True)


def download_file(time_range):
    filename = prefix + time_range + ".nc"
    url = base_url + filename
    output_path = output_dir + "/" + filename
    temporary_path = output_path + ".part"

    if os.path.isfile(output_path) and os.path.getsize(output_path) > 0:
        return "SKIP: " + filename + " (already exists)"

    if os.path.exists(temporary_path):
        os.remove(temporary_path)

    try:
        print("START: " + filename, flush=True)
        opener = build_opener()
        with opener.open(url, timeout=120) as source, open(temporary_path, "wb") as target:
            while True:
                chunk = source.read(8 * 1024 * 1024)
                if not chunk:
                    break
                target.write(chunk)

        if os.path.getsize(temporary_path) == 0:
            raise RuntimeError("downloaded file is empty")

        os.replace(temporary_path, output_path)
        size_gb = os.path.getsize(output_path) / 1e9
        return "DONE: " + filename + " (" + str(round(size_gb, 2)) + " GB)"

    except Exception as error:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
        return "FAILED: " + filename + " | " + str(error)


print("Variable: fixed-SST TREFHT", flush=True)
print("Output directory: " + output_dir, flush=True)
print("Concurrent downloads: " + str(max_workers), flush=True)

failed = []
with ThreadPoolExecutor(max_workers=max_workers) as executor:
    futures = [executor.submit(download_file, time_range) for time_range in time_ranges]
    for future in as_completed(futures):
        result = future.result()
        print(result, flush=True)
        if result.startswith("FAILED"):
            failed.append(result)

if failed:
    print(str(len(failed)) + " downloads failed", flush=True)
    raise SystemExit(1)

print("All fixed-SST TREFHT downloads finished successfully.", flush=True)
