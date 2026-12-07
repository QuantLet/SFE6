"""Long straddle, calibrated to the Chapter 1 market snapshot.

Author: Daniel Traian Pele
"""
import datetime as dt
import math
import statistics
from math import exp, log, sqrt
from statistics import NormalDist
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

START, END = "2026-08-27", "2026-11-25"
DAYS = (dt.date.fromisoformat(END) - dt.date.fromisoformat(START)).days
T = DAYS / 365
AMZN = history("AMZN.US")
S0, ST = AMZN[START], AMZN[END]
RATE = history("SVENY01")[START] / 100
pretrade = [AMZN[day] for day in sorted(AMZN) if day <= START][-61:]
if len(pretrade) != 61:
    raise ValueError("A full window of 60 daily log returns is required.")
SIGMA = statistics.stdev(math.log(b / a) for a, b in zip(pretrade, pretrade[1:])) * math.sqrt(252)
K = 5 * round(S0 / 5)
LOW, HIGH = K - 20, K + 20
GROWTH = math.exp(RATE * T)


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

def premium(kind, strike):
    if kind == "share":
        return S0
    normal = NormalDist()
    total_vol = SIGMA * sqrt(T)
    d1 = (log(S0 / strike) + (RATE + .5 * SIGMA**2) * T) / total_vol
    d2 = d1 - total_vol
    if kind == "call":
        return S0 * normal.cdf(d1) - strike * exp(-RATE*T) * normal.cdf(d2)
    if kind == "put":
        return strike * exp(-RATE*T) * normal.cdf(-d2) - S0 * normal.cdf(-d1)
    raise ValueError(kind)

def leg_value(kind, strike, spot):
    if kind == "share":
        return spot
    if kind == "call":
        return np.maximum(spot - strike, 0.)
    if kind == "put":
        return np.maximum(strike - spot, 0.)
    raise ValueError(kind)

def calculate(legs, spot):
    payoff = sum(q * leg_value(kind, strike, spot) for q, kind, strike in legs)
    cost = sum(q * premium(kind, strike) for q, kind, strike in legs)
    return payoff, payoff - GROWTH * cost, cost

def run(name, legs):
    strikes = sorted({strike for _, kind, strike in legs if kind != "share"})
    grid = np.unique(np.r_[np.linspace(.65*S0, 1.35*S0, 361), strikes, ST])
    payoff, profit, cost = calculate(legs, grid)
    realized, net, _ = calculate(legs, ST)
    write_csv(name, ["terminal_stock_USD", "payoff_USD", "profit_at_expiry_USD"],
              zip(grid, payoff, profit))
    write_csv(name + "_legs", ["quantity", "instrument", "strike_USD", "unit_cost_at_inception_USD"],
              [(q, kind, strike if kind != "share" else "", premium(kind, strike)) for q, kind, strike in legs])
    xlabel = "Amazon share price at expiry (USD)"
    fig, ax = axes(xlabel, "USD per share")
    ax.plot(grid, payoff, color="#0057D9", label="Payoff")
    ax.plot(grid, profit, "--", color="#E84A00", label="Profit at expiry")
    for strike in strikes:
        ax.axvline(strike, color="0.7", ls=":", lw=.7)
    ax.scatter([ST], [realized], color="#BA007C", s=24, zorder=3, label="Observed close, 25 Nov 2026")
    break_even = np.array([K - GROWTH*cost, K + GROWTH*cost])
    _, at_break_even, _ = calculate(legs, break_even)
    np.testing.assert_allclose(at_break_even, 0, atol=1e-10)
    ax.scatter(break_even, [0, 0], marker="o", facecolors="none", edgecolors="#E84A00", zorder=4)
    for price in break_even:
        ax.annotate(f"{price:.2f}", (price, 0), xytext=(0, -12), textcoords="offset points",
                    ha="center", fontsize=8)
    legend(fig)
    save(fig, name)
    scheme(name + "Scheme", "Profit", 95, (30, 90),
           [((10, 48, 91), (75, 37, 80), "-"), ((10, 48, 82), (45, 45, 79), ":"), ((14, 48, 84), (84, 50, 50), ":"),
            ((9, 11), (37, 37), "-"), ((9, 11), (45, 45), "-"), ((9, 11), (50, 50), "-")],
           [(48, 57, "$K$", {}), (50, 33, "Straddle", {"fontsize": 9}), (21, 41.5, "Long call", {"fontsize": 9}),
            (34, 76, "Long put", {"fontsize": 9}), (7, 37, "$-(C_0+P_0)$", {"ha": "right"}),
            (7, 45, "$-C_0$", {"ha": "right"}), (7, 50, "$-P_0$", {"ha": "right"})])
    write_csv(name + "_summary", ["initial_cost_USD", "terminal_payoff_USD", "terminal_profit_USD"],
              [[cost, realized, net]])
    return {"initial_cost": cost, "terminal_payoff": float(realized), "terminal_profit": float(net)}


LEGS = [(1, "call", K), (1, "put", K)]

if __name__ == "__main__":
    print(run("SFSbottomstraddle", LEGS))
