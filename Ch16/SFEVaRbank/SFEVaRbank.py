"""Changes in the value of a bond portfolio and RMA and EMA forecasts of its Value at Risk (Section 16.4.1, Figure 16.1).

Zero-coupon US Treasury bonds with 2, 5, 10 and 30 years to maturity, exposure of 1 million USD each, yields of Guerkaynak,
Sack and Wright (Federal Reserve Board). The log return of a bond with maturity m is -m times the change in its yield.
The functions of this file are used by the other Quantlets of the chapter.

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
BONDS = {"US2": 2, "US5": 5, "US10": 10, "US30": 30}
STOCKS = ("ALLIANZ", "BASF", "DEUTSCHE TELEKOM", "SAP", "SIEMENS")
N, GAMMA, Z99 = 250, .94, 2.3263478740408408


def load():
    data = {}
    with (OUTPUT / "observations.csv").open() as f:
        for r in csv.DictReader(f):
            data.setdefault(r["series"], {})[r["date"]] = float(r["value"])
    return data


def portfolios():
    """Exposure vectors (in millions) and log returns of the three portfolios: name -> (dates, returns, exposures)."""
    data, out = load(), {}
    d = sorted(data["US2"])
    y = np.array([[data[k][t] for k in BONDS] for t in d]) / 100
    out["bonds"] = np.array(d[1:]), -np.diff(y, axis=0) * np.array(list(BONDS.values())), np.ones(4)
    d = sorted(data["SAP"])
    out["stocks"] = np.array(d[1:]), np.diff(np.log([[data[k][t] for k in STOCKS] for t in d]), axis=0), np.ones(5)
    d = sorted(data["BTC"])
    out["bitcoin"] = np.array(d[1:]), np.diff(np.log([[data["BTC"][t]] for t in d]), axis=0), np.ones(1)
    return out


def rma(Y, w, n=N):
    """sigma_t of the rectangular moving average; entry i is the forecast for day i (nan for the first n days)."""
    s = np.concatenate([[0], np.cumsum((Y @ w) ** 2)])
    out = np.full(len(Y), np.nan)
    out[n:] = np.sqrt((s[n:-1] - s[:-n - 1]) / n)
    return out


def ema(Y, w, n=N, g=GAMMA):
    """sigma_t of the exponential moving average with normalised weights g^k, k = 0, ..., n - 1."""
    k = g ** np.arange(n) * (1 - g) / (1 - g ** n)
    out = np.full(len(Y), np.nan)
    out[n:] = np.sqrt(np.convolve((Y @ w) ** 2, k)[n - 1:len(Y) - 1])
    return out


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    d, Y, w = portfolios()["bonds"]
    L, s = 1000 * Y @ w, {"RMA": 1000 * rma(Y, w), "EMA": 1000 * ema(Y, w)}
    t = d.astype("datetime64[D]")
    fig, ax = plt.subplots(2, 1, figsize=(5.5, 5), layout="constrained")
    for a, (lo, hi) in zip(ax, (("1993-01-01", "1995-12-31"), ("2021-01-01", "2023-12-31"))):
        k = (d >= lo) & (d <= hi)
        a.plot(t[k], L[k], ".", color="#9A9A9A", ms=2.5)
        c = k & (np.abs(L) > Z99 * s["EMA"])
        a.plot(t[c], L[c], "x", color="black", ms=4, mew=.8)
        for m, col, ls in (("RMA", "#0057D9", "--"), ("EMA", "#E84A00", "-")):
            for sign in (-1, 1):
                a.plot(t[k], sign * Z99 * s[m][k], ls, color=col, lw=1)
        a.set_ylabel("P/L in 1000 USD")
        ticks = np.arange(lo[:7], str(int(hi[:4]) + 1) + "-02", 6, dtype="datetime64[M]")
        a.set_xticks(ticks.astype("datetime64[D]"), [str(x) for x in ticks])
        a.spines[["top", "right"]].set_visible(False)
    for e in ("pdf", "png"):
        fig.savefig(OUTPUT / f"SFEVaRbank.{e}", dpi=200, transparent=True, metadata={"CreationDate": None, "ModDate": None} if e == "pdf" else {"Software": None})
    plt.close(fig)
    with (OUTPUT / "SFEVaRbank.csv").open("w", newline="") as f:
        c = csv.writer(f)
        c.writerow(["date", "profit_loss", "VaR01_RMA", "VaR01_EMA"])
        c.writerows((a, f"{b:.4f}", f"{-Z99 * x:.4f}", f"{-Z99 * y:.4f}") for a, b, x, y in zip(d[N:], L[N:], s["RMA"][N:], s["EMA"][N:]))
    out = {}
    for y in sorted({x[:4] for x in d[N:]}):
        k = np.array([x[:4] == y for x in d])
        k[:N] = False
        out[y] = {"n": int(k.sum()), "sd": float(L[k].std()), **{m: (int((L[k] < -Z99 * s[m][k]).sum()), int((L[k] > Z99 * s[m][k]).sum())) for m in s}, **{"ratio" + m: float((L[k] / s[m][k]).std()) for m in s}, **{"worst" + m: float((-L[k] / s[m][k] / Z99).max()) for m in s}}
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
