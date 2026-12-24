"""Build observations.csv for SFEharRV from the monthly BTCUSDT 5-minute files of Binance (needs an internet connection).

Source: https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/5m/, January 2018 - November 2026. For every UTC day the file
contains the last close, the sum of the squared 5-minute log returns (from the last close of the previous day to 24:00) and
the number of 5-minute bars. A gap in the trading record enters as one return over the gap. The archives are checked against the
SHA-256 sums published by Binance. Usage: python build_observations.py [folder with downloaded files]

Author: Daniel Traian Pele
"""
import csv
import hashlib
import io
import sys
import tempfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

URL = "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/5m/"
FILES = [f"BTCUSDT-5m-{y}-{m:02d}.zip" for y in range(2018, 2027) for m in range(1, 13) if (y, m) <= (2026, 11)]


def read(name, folder):
    path = folder / name
    if not path.exists():
        path.write_bytes(urllib.request.urlopen(URL + name, timeout=60).read())
    raw = path.read_bytes()
    want = urllib.request.urlopen(URL + name + ".CHECKSUM", timeout=60).read().decode().split()[0]
    assert hashlib.sha256(raw).hexdigest() == want, name
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        rows = [r.split(",") for r in z.read(z.namelist()[0]).decode().splitlines() if r[0].isdigit()]
    t = np.array([int(r[0]) for r in rows])
    return np.where(t > 10 ** 14, t // 1000, t), np.array([float(r[4]) for r in rows])   # microseconds since 2025


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp())
    with ThreadPoolExecutor(6) as pool:
        parts = list(pool.map(lambda n: read(n, folder), FILES))
    t, p = np.concatenate([a for a, _ in parts]), np.concatenate([b for _, b in parts])
    assert np.all(np.diff(t) > 0)
    day, r = t // 86_400_000, np.r_[np.nan, np.diff(np.log(p))]
    with (Path(__file__).resolve().parent / "observations.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "close", "realised_variance_5min", "bars"])
        for d in np.unique(day)[1:]:
            k = day == d
            w.writerow([np.datetime64(int(d), "D"), p[k][-1], f"{np.sum(r[k] ** 2):.10f}", int(k.sum())])


if __name__ == "__main__":
    main()
