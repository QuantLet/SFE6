"""Volatility of DAX and FTSE 100 returns: GARCH(1,1) and one-sided kernel estimate (Section 13.3.2, Figure 13.10).

Daily log returns in percent, December 2016 - November 2026 (EODHD; FTSE 100 represented by the iShares ETF). GARCH(1,1) with
constant mean, Gaussian QML over the whole sample. Kernel: weights K((t-k)/h), k < t, half of a Gaussian density, so that only
past squared returns enter. h minimises the one-step prediction error sum of (e_t^2 - s2_t)^2, t > 250 (final prediction error
type criterion). For comparison: the usual two-sided Nadaraya-Watson estimate, which also uses the returns after t.

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np
from arch import arch_model
from scipy.signal import fftconvolve

OUTPUT = Path(__file__).resolve().parent
START = 250
BANDS = np.arange(2, 101)


def load():
    raw = {}
    with (OUTPUT / "observations.csv").open() as f:
        for r in csv.DictReader(f):
            raw.setdefault(r["series"], []).append((r["date"], float(r["value"])))
    return {k: (np.array([d for d, _ in v[1:]], dtype="datetime64[D]"), 100 * np.diff(np.log([x for _, x in v]))) for k, v in raw.items()}


def one_sided(e2, h):
    """sum_{k<t} K((t-k)/h) e2_k / sum_{k<t} K((t-k)/h)."""
    k = np.exp(-.5 * (np.arange(1, len(e2)) / h) ** 2)
    num = fftconvolve(e2, k)[:len(e2) - 1]
    return np.r_[np.nan, num / np.cumsum(k)]


def two_sided(e2, h):
    n = len(e2)
    k = np.exp(-.5 * (np.arange(1 - n, n) / h) ** 2)
    part = slice(n - 1, 2 * n - 1)
    return fftconvolve(e2, k)[part] / fftconvolve(np.ones(n), k)[part]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 1, figsize=(5.5, 3.9), sharex=True, sharey=True, layout="constrained")
    out, rows = {}, []
    for ax, (name, (d, y)) in zip(axes, load().items()):
        r = arch_model(y, mean="Constant", vol="GARCH", p=1, q=1, dist="normal", rescale=False).fit(disp="off", options={"ftol": 1e-10})
        e2 = (y - y.mean()) ** 2
        fpe = np.array([np.mean((e2[START:] - one_sided(e2, h)[START:]) ** 2) for h in BANDS])
        h = int(BANDS[fpe.argmin()])
        g, k1, k2 = np.asarray(r.conditional_volatility), np.sqrt(one_sided(e2, h)), np.sqrt(two_sided(e2, h))
        rows += [[str(a), name, *(round(float(v), 6) for v in b)] for a, b in zip(d[START:], zip(g[START:], k1[START:], k2[START:]))]
        mse = {m: float(np.mean((e2[START:] - v[START:] ** 2) ** 2)) for m, v in (("garch", g), ("kernel", k1), ("two", k2))}
        out[name] = {"omega": float(r.params["omega"]), "alpha": float(r.params["alpha[1]"]), "beta": float(r.params["beta[1]"]), "h": h,
                     "corr": float(np.corrcoef(g[START:], k1[START:])[0, 1]), "mse": mse, "sd": float(y.std()),
                     "peak": (str(d[START:][g[START:].argmax()]), float(g[START:].max()), str(d[START:][k1[START:].argmax()]), float(k1[START:].max()))}
        ax.spines[["top", "right"]].set_visible(False)
        ax.plot(d[START:], g[START:], color="#0057D9", lw=.9, label="GARCH(1,1)")
        ax.plot(d[START:], k1[START:], color="#E84A00", lw=.9, label="one-sided kernel")
        ax.set(title=f"{name}, $h={h}$ days", ylabel=r"$\hat\sigma_t$ in %", ylim=(0, None), xlim=(d[START], d[-1]))
    axes[0].legend(frameon=False, fontsize=8)
    with (OUTPUT / "SFEvolgarchest.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "series", "garch", "kernel_one_sided", "kernel_two_sided"])
        w.writerows(rows)
    fig.savefig(OUTPUT / "SFEvolgarchest.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEvolgarchest.png", dpi=180, transparent=True)
    plt.close(fig)
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
