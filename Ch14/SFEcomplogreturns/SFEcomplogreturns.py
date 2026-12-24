"""Daily log returns of the FTSE 100, Bayer, Siemens and Volkswagen (Section 14.7.1, Figure 14.4).

Daily log returns in percent, December 2016 - November 2026, dividend-adjusted closes (EODHD); the FTSE 100 is represented by the
iShares Core FTSE 100 ETF.

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
SERIES = ("FTSE 100", "BAYER", "SIEMENS", "VOLKSWAGEN")


def load():
    raw = {}
    with (OUTPUT / "observations.csv").open() as f:
        for r in csv.DictReader(f):
            raw.setdefault(r["series"], []).append((r["date"], float(r["value"])))
    return {s: (np.array([d for d, _ in raw[s]][1:]), 100 * np.diff(np.log([x for _, x in raw[s]]))) for s in SERIES}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    data = load()
    fig, ax = plt.subplots(4, 1, figsize=(5.5, 5.2), sharex=True, layout="constrained")
    out = {}
    for a, (s, (d, y)) in zip(ax, data.items()):
        a.plot(d.astype("datetime64[D]"), y, color="#0057D9", lw=.5)
        a.set(title=s if s == "FTSE 100" else s.title(), ylabel="Return in %")
        a.spines[["top", "right"]].set_visible(False)
        out[s] = {"n": len(y), "first": str(d[0]), "last": str(d[-1]), "min": (str(d[y.argmin()]), float(y.min())), "max": (str(d[y.argmax()]), float(y.max()))}
    for e in ("pdf", "png"):
        fig.savefig(OUTPUT / f"SFEcomplogreturns.{e}", dpi=200, transparent=True, metadata={"CreationDate": None, "ModDate": None} if e == "pdf" else {"Software": None})
    plt.close(fig)
    with (OUTPUT / "SFEcomplogreturns.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "series", "log_return_percent"])
        w.writerows([[d, s, round(v, 6)] for s, (dd, y) in data.items() for d, v in zip(dd, y)])
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
