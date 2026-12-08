"""Download Himawari-9 Target-area band 13 (2.5-minute scans, 1000 x 1000 km, moved by JMA to follow storms).

    python jap_download.py --start 2023-08-14T12:00 --hours 6 --name lan

Files go to data_himawari/<name>/ (decompressed .DAT). For the first scan of each hour it prints the
centre latitude/longitude and coldest temperature, so you can check the box really covers the typhoon.
"""

import argparse
import bz2
import datetime as dt
import os
import shutil

import numpy as np
import s3fs
from satpy import Scene

PREFIX = "noaa-himawari9/AHI-L1b-Target"   # Target area = Region 3, files ..._B13_R301 ... R304_...

p = argparse.ArgumentParser()
p.add_argument("--start", required=True, help="UTC, e.g. 2023-08-14T12:00")
p.add_argument("--hours", type=float, default=6)
p.add_argument("--name", required=True)
args = p.parse_args()

fs = s3fs.S3FileSystem(anon=True)
out = os.path.join("data_himawari", args.name)
os.makedirs(out, exist_ok=True)
t, end = dt.datetime.fromisoformat(args.start), dt.datetime.fromisoformat(args.start) + dt.timedelta(hours=args.hours)
n_files = 0
while t < end:  # one folder per 10-minute timeline, four Target scans in each
    files = sorted(fs.glob(f"{PREFIX}/{t:%Y/%m/%d/%H%M}/*_B13_R30*"))
    if not files:
        print(f"{t:%Y-%m-%d %H:%M}: no Target-area band 13 files")
    for f in files:
        dat = os.path.join(out, os.path.basename(f)[:-4])  # strip ".bz2"
        if not os.path.exists(dat):
            with fs.open(f, "rb") as fin, open(dat, "wb") as fout:
                shutil.copyfileobj(bz2.BZ2File(fin), fout)
        n_files += 1
    if files and t.minute == 0:
        scn = Scene(filenames=[os.path.join(out, os.path.basename(files[0])[:-4])], reader="ahi_hsd")
        scn.load(["B13"], calibration="brightness_temperature")
        bt = scn["B13"].values
        lon, lat = scn["B13"].attrs["area"].get_lonlat(bt.shape[0] // 2, bt.shape[1] // 2)
        print(f"{t:%Y-%m-%d %H:%M}: {len(files)} scans, centre ({lat:.1f}N, {lon:.1f}E), "
              f"coldest {np.nanmin(bt):.1f} K, shape {bt.shape}")
    t += dt.timedelta(minutes=10)
print(f"{n_files} files in {out}")
