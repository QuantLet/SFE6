"""Term structure of implied volatilities at the money: VDAX sub-indices and volatility indices of the S&P 500 (Section 20.1, Figure 20.2).

Author: Daniel Traian Pele
"""
import sys
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEVolaPCA"))
from SFEVolaPCA import BLUE, DAYS, GREY, MONTHS, PINK, RED, pyplot, save, vdax, vix, write  # noqa: E402

ROWS = (11, 31, 111, 231)                                               # days of the sample used in the fifth edition
DATES = ("2017-11-03", "2020-03-16", "2022-06-13", "2026-11-30")


def main():
    plt = pyplot()
    old, (day, x, _, _) = vdax(), vix()
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.8), layout="constrained")
    rows = []
    for a, lab, t, pts in ((ax[0], [f"day {k}" for k in ROWS], MONTHS, [old[k - 1] for k in ROWS]),
                           (ax[1], DATES, DAYS, [x[day == np.datetime64(d)][0] for d in DATES])):
        for l, y, c, s in zip(lab, pts, (BLUE, RED, PINK, GREY), ("-", "--", "-.", ":")):
            a.plot(t, y, s, marker="o", ms=3, lw=1.2, color=c, label=l)
            rows += [("VDAX" if a is ax[0] else "S&P 500", l, int(m), float(v)) for m, v in zip(t, y)]
        a.legend(frameon=False, fontsize=7.5)
    ax[0].set(title="VDAX sub-indices, 1996-1997", xlabel="months to maturity", ylabel="implied volatility in %", xticks=MONTHS[[0, 2, 3, 4, 5, 6, 7]])
    ax[1].set(title="S&P 500 (Cboe indices)", xlabel="days to maturity", xticks=(9, 93, 184, 365))
    save(fig, OUTPUT / "SFEVolaTermStructure")
    write(OUTPUT / "SFEVolaTermStructure.csv", ["index", "day", "maturity", "implied_vol_pct"], rows)
    w = (x / 100) ** 2 * DAYS / 365                                     # total variance; its increments are forward variances
    fwd = np.diff(w, axis=1) / np.diff(DAYS / 365)
    return {"inverted": float(100 * (x[:, 1] > x[:, 4]).mean()), "negative_forward": int((fwd < 0).any(axis=1).sum()), "negative_by_pair": (fwd < 0).sum(axis=0).tolist(), "n": len(x),
            "means": x.mean(axis=0), "vdax_mean": old.mean(axis=0), "vix_max": float(x[:, 1].max()), "y1_that_day": float(x[x[:, 1].argmax(), 4])}


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
