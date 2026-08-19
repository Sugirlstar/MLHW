#!/usr/bin/env python3

import os
from urllib.request import build_opener
from concurrent.futures import ThreadPoolExecutor, as_completed


# Parameters
variables = ["TREFHT", "V200"]
task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
variable = variables[task_id]
max_workers = 8

output_root = "/depot/wanglei/data/LENS"
output_dir = f"{output_root}/{variable}"

base_url = (
    "https://osdf-director.osg-htc.org/ncar/gdex/d651027/"
    "cesmLE/CESM-CAM5-BGC-LE/atm/proc/tseries/daily/"
    f"{variable}/"
)

prefix = f"b.e11.B1850C5CN.f09_g16.005.cam.h1.{variable}."

time_ranges = [
    "04020101-04991231",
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
    "21000101-22001231",
]

os.makedirs(output_dir, exist_ok=True)


def download_file(time_range):
    filename = f"{prefix}{time_range}.nc"
    url = base_url + filename
    output_path = f"{output_dir}/{filename}"
    temp_path = output_path + ".part"

    if os.path.isfile(output_path) and os.path.getsize(output_path) > 0:
        return f"SKIP: {filename} ({os.path.getsize(output_path) / 1e9:.2f} GB)"

    if os.path.exists(temp_path):
        os.remove(temp_path)

    try:
        print(f"START: {filename}", flush=True)
        opener = build_opener()

        with opener.open(url, timeout=120) as infile, open(temp_path, "wb") as outfile:
            while True:
                chunk = infile.read(8 * 1024 * 1024)
                if not chunk:
                    break
                outfile.write(chunk)

        if os.path.getsize(temp_path) == 0:
            raise RuntimeError("downloaded file is empty")

        os.replace(temp_path, output_path)
        return f"DONE: {filename} ({os.path.getsize(output_path) / 1e9:.2f} GB)"

    except Exception as error:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        return f"FAILED: {filename} | {error}"


print(f"Variable: {variable}", flush=True)
print(f"Output directory: {output_dir}", flush=True)
print(f"Concurrent downloads: {max_workers}", flush=True)

failed = []

with ThreadPoolExecutor(max_workers=max_workers) as executor:
    futures = {executor.submit(download_file, tr): tr for tr in time_ranges}

    for future in as_completed(futures):
        result = future.result()
        print(result, flush=True)
        if result.startswith("FAILED"):
            failed.append(result)

if failed:
    print(f"{len(failed)} downloads failed:", flush=True)
    for result in failed:
        print(result, flush=True)
    raise SystemExit(1)

print(f"All {variable} downloads finished successfully.", flush=True)
