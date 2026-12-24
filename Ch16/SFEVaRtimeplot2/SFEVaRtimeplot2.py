"""Time diagram of the losses of a bond portfolio beyond the 80% VaR, RMA and EMA, 2020-2023 (Section 16.4.1, Figure 16.3).

The number of exceedances per quarter shows whether they are spread evenly over time.

Author: Daniel Traian Pele
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import stats

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEVaRbank"))
sys.path.insert(0, str(OUTPUT.parent / "SFEVaRmodels"))
from SFEVaRbank import ema, portfolios, rma  # noqa: E402
from SFEVaRmodels import lr_tests  # noqa: E402

U = stats.norm.ppf(.8)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    d, Y, w = portfolios()["bonds"]
    k = (d >= "2020-01-01") & (d <= "2023-12-31")
    t, quarter = d[k].astype("datetime64[D]"), np.array([f"{x[:4]}Q{(int(x[5:7]) + 2) // 3}" for x in d[k]])
    names = np.unique(quarter)
    size = np.array([(quarter == q).sum() for q in names])
    fig, ax = plt.subplots(2, 2, figsize=(5.5, 3.6), sharex="col", height_ratios=(1, 3), layout="constrained")
    out, hits = {}, {}
    for j, (m, f) in enumerate((("RMA", rma), ("EMA", ema))):
        z = -(Y @ w)[k] / f(Y, w)[k]
        h = z > U
        hits[m] = h
        c = np.array([h[quarter == q].sum() for q in names])
        ax[0, j].vlines(t[h], 0, 1, color=("#0057D9", "#E84A00")[j], lw=.5)
        ax[0, j].set_yticks([])
        ax[0, j].set_title(m, fontsize=9)
        x = np.array([t[quarter == q][len(t[quarter == q]) // 2] for q in names])
        ax[1, j].bar(x, 100 * c / size, width=70, color=("#0057D9", "#E84A00")[j])
        ax[1, j].axhline(20, color="black", lw=.8, ls=":")
        ax[1, j].set_ylim(0, 50)
        ax[1, j].set_xticks(np.array(["2020-01-01", "2021-01-01", "2022-01-01", "2023-01-01"], "datetime64[D]"), ["2020", "2021", "2022", "2023"])
        for a in ax[:, j]:
            a.spines[["top", "right"]].set_visible(False)
        chi = ((c - .2 * size) ** 2 / (.16 * size)).sum()
        uc, ind, _ = lr_tests(h, .2)
        out[m] = {"n": len(h), "hits": int(h.sum()), "min": float((c / size).min()), "max": float((c / size).max()), "chi2": float(chi), "p": float(stats.chi2.sf(chi, len(names))), "ind": float(ind), "quarters": len(names), "rates": dict(zip(names.tolist(), np.round(c / size, 2).tolist()))}
    ax[1, 0].set_ylabel("Exceedances per quarter in %")
    for e in ("pdf", "png"):
        fig.savefig(OUTPUT / f"SFEVaRtimeplot2.{e}", dpi=200, transparent=True, metadata={"CreationDate": None, "ModDate": None} if e == "pdf" else {"Software": None})
    plt.close(fig)
    with (OUTPUT / "SFEVaRtimeplot2.csv").open("w", newline="") as f:
        c = csv.writer(f)
        c.writerow(["date", "exceedance_RMA", "exceedance_EMA"])
        c.writerows(zip(d[k], hits["RMA"].astype(int), hits["EMA"].astype(int)))
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
