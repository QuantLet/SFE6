"""USD settlement of a long and a short EUR forward, and the close-out of the long position on 9 October 2026.

Author: Daniel Traian Pele
"""
from decimal import Decimal
import numpy as np
from pathlib import Path
import csv

OUTPUT = Path(__file__).resolve().parent

def history(series):
    with (OUTPUT / "observations.csv").open() as data:
        return {row["date"]: float(row["value"]) for row in csv.DictReader(data)
                if row["series"] == series}

def write_csv(name, header, values):
    with (OUTPUT / (name + ".csv")).open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(header)
        writer.writerows(values)


FIGSIZE = (5.5, 3.29)
# Panels (a) and (b) share the figure size and the axes frame, so they align when stacked.
FRAME = (0.16, 0.25, 0.80, 0.71)

def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "mathtext.fontset": "cm"})
    fig = plt.figure(figsize=FIGSIZE)
    return fig, fig.add_axes(FRAME)

def axes(xlabel, ylabel):
    fig, ax = figure()
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(0, color="0.6", linewidth=.7)
    return fig, ax

def legend(fig):
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.0), ncols=3, frameon=False, fontsize=8)

def scheme(name, ylabel, xmax, ylim, lines, labels):
    """Panel (a): the textbook diagram, drawn in the frame of panel (b)."""
    fig, ax = figure()
    ax.axis("off")
    ax.set(xlim=(10, xmax), ylim=ylim)
    arrow = dict(arrowstyle="-|>", lw=.8, color="black", shrinkA=0, shrinkB=0)
    ax.annotate("", xy=(xmax - 4, 60), xytext=(10, 60), arrowprops=arrow)
    ax.annotate("", xy=(10, ylim[1] - 2), xytext=(10, ylim[0]), arrowprops=arrow)
    ax.text(xmax - 3, 60, "$S_T$", va="center", fontsize=11)
    ax.text(10, ylim[1] - 1, ylabel, ha="center", va="bottom", fontsize=10)
    for xs, ys, style in lines:
        ax.plot(xs, ys, style, color="black", lw=1.3 if style == "-" else 1.1)
    for x, y, text, kw in labels:
        ax.text(x, y, text, **{"ha": "center", "va": "center", "fontsize": 10, **kw})
    save(fig, name)

def save(fig, name):
    import matplotlib.pyplot as plt
    fig.savefig(OUTPUT / (name + ".pdf"), transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / (name + ".png"), dpi=180, transparent=True)
    plt.close(fig)

START, END, CLOSE = "2026-08-27", "2026-11-25", "2026-10-09"
FX = history("EURUSD.FOREX")
NOTIONAL = 1_000_000
STRIKE = Decimal(str(FX[START])).quantize(Decimal("0.01"))
def closeout():
    """Close out the long forward on CLOSE by selling a forward with the same maturity.

    The forward price follows covered interest parity, F = S exp((r - d) tau), with the one-year
    US Treasury zero yield as r and the one-year AAA euro-area zero yield as d, both held flat.
    """
    import datetime as dt
    days = (dt.date.fromisoformat(END) - dt.date.fromisoformat(CLOSE)).days
    tau = days / 365
    spot = history("DEXUSEU")[CLOSE]
    r_usd, r_eur = history("SVENY01")[CLOSE] / 100, history("ECB.AAA.SR_1Y")[CLOSE] / 100
    fwd = spot * np.exp((r_usd - r_eur) * tau)
    k = float(STRIKE)
    upfront = NOTIONAL * (k - fwd) * np.exp(-r_usd * tau)   # paid by the importer for a short at K
    locked = NOTIONAL * (fwd - k)                             # combined payoff with a short at F
    assert abs(upfront - (-locked) * np.exp(-r_usd * tau)) < 1e-6
    return {"spot": spot, "r_usd": r_usd, "r_eur": r_eur, "days": days, "forward": float(fwd),
            "upfront": float(upfront), "locked": float(locked)}

def main():
    spot = Decimal(str(FX[END]))
    pnl = NOTIONAL * (spot - STRIKE)
    write_csv("SFEforwardFX", ["inception", "expiry", "EUR_notional", "spot_initial_USD_per_EUR",
                               "delivery_USD_per_EUR", "spot_final_USD_per_EUR", "long_USD", "short_USD"],
              [[START, END, NOTIONAL, FX[START], STRIKE, spot, pnl, -pnl]])
    invoice = NOTIONAL * spot
    locked_cost = invoice - pnl
    assert locked_cost == NOTIONAL * STRIKE
    c = closeout()
    offset = NOTIONAL * (Decimal(str(c["forward"])) - spot)
    write_csv("SFEforwardFX_closeout",
              ["closeout_date", "spot_USD_per_EUR_DEXUSEU", "r_USD_cc", "r_EUR_cc", "days_to_delivery",
               "forward_USD_per_EUR", "delivery_USD_per_EUR", "upfront_same_K_USD", "locked_payoff_USD"],
              [[CLOSE, c["spot"], c["r_usd"], c["r_eur"], c["days"], c["forward"], STRIKE,
                c["upfront"], c["locked"]]])
    write_csv("SFEforwardFX_invoice",
              ["spot_invoice_USD", "long_forward_USD", "hedged_cost_USD", "offset_forward_USD",
               "combined_forward_payoff_USD", "invoice_cost_after_offset_USD"],
              [[invoice, pnl, locked_cost, offset, pnl + offset, invoice - pnl - offset]])
    grid = np.linspace(float(STRIKE) - .12, float(STRIKE) + .12, 241)
    values = NOTIONAL * (grid - float(STRIKE)) / 1000
    fig, ax = axes("EUR/USD at expiry (USD per EUR)", "Payoff (USD thousands)")
    ax.plot(grid, values, label="Long EUR", color="#0057D9")
    ax.plot(grid, -values, "--", label="Short EUR", color="#E84A00")
    ax.scatter(float(spot), float(pnl)/1000, s=26, color="#BA007C", zorder=3, label="Observed close, 25 Nov 2026")
    legend(fig)
    save(fig, "SFEforwardFX")
    scheme("SFEforwardFXScheme", "Payoff", 95, (30, 90),
           [((22, 74), (34, 86), "-"), ((24, 74), (84, 34), "-")],
           [(48, 56, "$K$", {}), (70, 72, "Long position", {"fontsize": 9}), (77, 41, "Short position", {"fontsize": 9})])
    return pnl

if __name__ == "__main__":
    print(main())
