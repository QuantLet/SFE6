"""Principal components of the term structure of implied volatilities (Section 20.2, Tables 20.2 and 20.3); data and functions of the chapter.

Data
  observations_vdax.csv   VDAX sub-indices, 440 days from 18 March 1996 to 19 December 1997 (1, 2, 3, 6, 9, 12, 18, 24 months)
  observations_vix.csv    volatility indices of Cboe for 9, 30, 93, 184 and 365 days, S&P 500 and 3-month Treasury bill rate, 2011-2026
  vstoxx.txt              VSTOXX and its sub-indices, 1999-2016, downloaded from stoxx.com by vstoxx() if the file is missing

Author: Daniel Traian Pele
"""
import csv
import io
import urllib.request
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
BLUE, RED, PINK, GREY = "#0057D9", "#E84A00", "#BA007C", "#7A7A7A"
MONTHS = np.array([1, 2, 3, 6, 9, 12, 18, 24])
DAYS = np.array([9, 30, 93, 184, 365])
VSTOXX = "https://www.stoxx.com/document/Indices/Current/HistoricalData/h_vstoxx.txt"


def pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def save(fig, path):
    fig.savefig(f"{path}.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(f"{path}.png", dpi=180, transparent=True)


def write(path, head, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows([[round(v, 6) if isinstance(v, float) else v for v in r] for r in rows])


def vdax():
    """440 x 8 matrix of the VDAX sub-indices in percent."""
    return np.loadtxt(OUTPUT / "observations_vdax.csv", delimiter=",", skiprows=1)


def vix():
    """Dates, n x 5 matrix of the volatility indices in percent, S&P 500, interest rate."""
    with (OUTPUT / "observations_vix.csv").open() as f:
        r = list(csv.reader(f))[1:]
    x = np.array([a[1:] for a in r], dtype=float)
    return np.array([a[0] for a in r], dtype="datetime64[D]"), x[:, :5], x[:, 5], x[:, 6] / 100


def vstoxx():
    """Dates, VSTOXX (30 days) and n x 8 matrix of its sub-indices; days with missing values contain nan."""
    path = OUTPUT / "vstoxx.txt"
    if not path.exists():
        q = urllib.request.Request(VSTOXX, headers={"User-Agent": "Mozilla/5.0"})
        path.write_bytes(urllib.request.urlopen(q, timeout=60).read())
    r = [a for a in csv.reader(io.StringIO(path.read_text("latin1"))) if a and a[0][:1].isdigit()]
    day = np.array(["-".join(a[0].strip().split(".")[::-1]) for a in r], dtype="datetime64[D]")
    num = lambda s: float(s) if s.strip().replace(".", "", 1).isdigit() else np.nan
    x = np.array([[num(v) for v in (a[1:10] + [""] * 9)[:9]] for a in r])
    return day, x[:, 0], x[:, 1:]


def pca(d):
    """Eigenvalues in decreasing order and eigenvectors (first element positive) of the covariance matrix of the rows of d."""
    lam, g = np.linalg.eigh(np.cov(d, rowvar=False))
    lam, g = lam[::-1], g[:, ::-1]
    return lam, g * np.where(g[0] < 0, -1, 1)


def main():
    old, (day, x, _, _), (dv, _, sub) = vdax(), vix(), vstoxx()
    sub = sub[~np.isnan(sub).any(axis=1)]
    sets = {"VDAX, daily": np.diff(old, axis=0), "VSTOXX, daily": np.diff(sub, axis=0), "VIX, daily": np.diff(x, axis=0), "VIX, daily, logs": np.diff(np.log(x), axis=0)}
    for k in range(5):
        sets[f"VDAX, weekly {k + 1}"] = np.diff(old[k::5], axis=0)
        sets[f"VIX, weekly {k + 1}"] = np.diff(x[k::5], axis=0)
    for name, d in (("VDAX", sets["VDAX, daily"]), ("VIX", sets["VIX, daily"])):
        h = len(d) // 2
        sets[f"{name}, half 1"], sets[f"{name}, half 2"] = d[:h], d[-h:]
    out, rows = {"n_vix": len(x), "first": str(day[0]), "last": str(day[-1]), "n_vstoxx": len(sub), "vstoxx_last": str(dv[-1])}, []
    for name, d in sets.items():
        lam, _ = pca(d)
        out[name] = {"n": len(d), "share": 100 * lam / lam.sum(), "cum": 100 * np.cumsum(lam) / lam.sum()}
        rows += [(name, len(d), k + 1, float(a), float(b)) for k, (a, b) in enumerate(zip(out[name]["share"], out[name]["cum"]))]
    write(OUTPUT / "SFEVolaPCA.csv", ["data", "differences", "component", "share_pct", "cumulative_pct"], rows)
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
