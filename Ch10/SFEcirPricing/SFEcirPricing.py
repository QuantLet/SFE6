"""Zero-coupon bond prices and yields of the estimated CIR model against the US Treasury curve (Table 10.4, Figure 10.4).

CIR parameters: maximum likelihood estimates of SFECIRmle (1998-2026), passed in by reproduce.py; when the script
runs alone it uses the published estimates of Table 10.3 (DEFAULT below). Short rate: the 3-month bill rate DTB3 on 27 August 2026. Market: Gurkaynak-Sack-Wright zero-coupon
yields (SVENY, continuous compounding) on 27 August 2026. The 3-month bond is the textbook example of the fifth
edition (tau = 0.25).

Author: Daniel Traian Pele
"""
import csv
from math import exp, log, sqrt
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent
DATE = "2026-08-27"
DEFAULT = (0.1656831802811713, 0.019394943060889104, 0.07772001470907089)


def cir_bond(r, tau, a, b, s):
    psi = sqrt(a * a + 2 * s * s)
    g = 2 * psi + (a + psi) * (exp(psi * tau) - 1)
    B = 2 * (exp(psi * tau) - 1) / g
    A = 2 * a * b / s ** 2 * log(2 * psi * exp((a + psi) * tau / 2) / g)
    return exp(A - B * r)


def main(params=DEFAULT):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    a, b, s = params
    with (OUTPUT / "observations.csv").open() as f:
        rows = list(csv.DictReader(f))
    r0 = next(float(x["value"]) for x in rows if x["series"] == "DTB3" and x["date"] == DATE) / 100
    market = {int(x["series"][-2:]): float(x["value"]) / 100 for x in rows if x["series"].startswith("SVENY")}
    table = [(.25, cir_bond(r0, .25, a, b, s), None)]
    for m, y in sorted(market.items()):
        table.append((m, cir_bond(r0, m, a, b, s), y))
    with (OUTPUT / "SFEcirPricing.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["maturity", "cir_price", "cir_yield", "market_yield", "market_price"])
        for m, p, y in table:
            w.writerow([m, round(p, 6), round(-log(p) / m, 6), "" if y is None else y,
                        "" if y is None else round(exp(-y * m), 6)])
    import numpy as np
    taus = np.linspace(.1, 30, 300)
    fig, ax = plt.subplots(figsize=(5.5, 3.2), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    ax.plot(taus, [-100 * log(cir_bond(r0, t, a, b, s)) / t for t in taus], color="#0057D9", lw=1.4,
            label="CIR model (estimated 1998-2026)")
    m, y = zip(*sorted(market.items()))
    ax.plot(m, [100 * v for v in y], "o", color="#BA007C", ms=4, label="US Treasury zero curve (observed)")
    ax.set_xlabel("Maturity (years)")
    ax.set_ylabel("Zero-coupon yield (%)")
    ax.set_xlim(0, 31)
    fig.legend(loc="outside lower center", ncols=2, frameon=False, fontsize=7.5)
    fig.savefig(OUTPUT / "SFEcirPricing.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEcirPricing.png", dpi=180, transparent=True)
    plt.close(fig)
    return {"r0": r0, "table": table, "limit": 2 * a * b / (a + sqrt(a * a + 2 * s * s))}


if __name__ == "__main__":
    out = main()
    print(out["r0"], out["limit"])
    for row in out["table"]:
        print(row)
