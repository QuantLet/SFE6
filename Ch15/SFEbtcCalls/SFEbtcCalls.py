"""Bitcoin calls: Black-Scholes, GARCH and TGARCH prices against transaction prices (Section 15.6.2, Table 15.5, Figure 15.6).

Transaction prices of Deribit, September to November 2026, weekdays, the trade of each call that is closest to 16:00 UTC (at most one
hour away). Prices are quoted in bitcoin, i.e. relative to the forward price F, which is recovered from price and implied volatility
of all trades of the day with the same expiry. Model prices are E^Q[(S_T - K)^+]/F under the risk neutral measure of Duan with the
parameters of SFEgarchM (estimated from September 2022 to August 2026; for comparison also from January 2018) and the filtered variance of the trading day; no option price enters.
BS-hist: standard deviation of the last 250 daily returns. BS-implied: median implied volatility of the trades close to the money
with the nearest expiry on the previous trading day.

The trades are not distributed with the Quantlet, because Deribit does not allow the publication of its market data; if trades.csv is
missing, download_trades.py retrieves it (about 15 seconds). SFEbtcCalls.csv contains the mean losses and biases of Table 15.5.

Author: Daniel Traian Pele
"""
import csv
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

import download_trades

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEgarchM"))
import SFEgarchM  # noqa: E402

PATHS, SEED = 40_000, 2026
COLOURS = {"market": "black", "GARCH": "#0057D9", "TGARCH": "#E84A00", "BS-hist": "#BA007C"}
METHODS = ("BS-hist", "BS-implied", "GARCH", "TGARCH")
MONEYNESS = ((.8, .95), (.95, 1.05), (1.05, 1.25))
MATURITY = ((7, 30), (30, 90))


def bs(m, s):
    """Call price relative to the forward; m = K/F, s = sigma sqrt(T)."""
    d = -np.log(m) / s + s / 2
    return ndtr(d) - m * ndtr(d - s)


def trades():
    day, basis = defaultdict(dict), defaultdict(list)
    rows = []
    if not (OUTPUT / "trades.csv").exists():
        download_trades.main()
    with (OUTPUT / "trades.csv").open() as f:
        for r in csv.DictReader(f):
            t = datetime.strptime(r["time_utc"], "%Y-%m-%d %H:%M:%S")
            tau = (datetime.strptime(r["expiry"] + " 08", "%Y-%m-%d %H") - t).total_seconds() / 86400
            p, v, s, k = float(r["price_btc"]), float(r["iv"]) / 100, float(r["index_price"]), float(r["strike"])
            gap = abs((t - t.replace(hour=16, minute=0, second=0)).total_seconds())
            q = {"date": r["time_utc"][:10], "expiry": r["expiry"], "K": k, "type": r["type"], "p": p, "iv": v, "S": s, "tau": tau, "gap": gap}
            if p >= .002 and .1 < v < 3:
                g = lambda x: bs(k / x, v * sqrt(tau / 365)) - (0 if r["type"] == "C" else 1 - k / x) - p
                if g(.8 * s) * g(1.3 * s) < 0:
                    basis[q["date"], q["expiry"]].append(np.log(brentq(g, .8 * s, 1.3 * s) / s) / tau)
            rows.append(q)
    for q in rows:
        b = basis.get((q["date"], q["expiry"]))
        if not b:
            continue
        q["F"] = q["S"] * np.exp(np.median(b) * q["tau"])
        key = q["expiry"], q["K"], q["type"]
        if key not in day[q["date"]] or q["gap"] < day[q["date"]][key]["gap"]:
            day[q["date"]][key] = q
    return dict(sorted(day.items()))


def variances(y, x):
    """Conditional variance (percent^2) of the day after each return."""
    w, a1, a2, b, lam = x
    s2, out = y.var(), []
    for v in y:
        e = v - lam * sqrt(s2)
        s2 = w + (a1 if e < 0 else a2) * e * e + b * s2
        out.append(s2)
    return np.array(out)


def simulate(s2, x, horizons, seed):
    """Terminal price relative to the forward under the measure of Duan; antithetic variables, last day shortened."""
    w, a1, a2, b, lam = x
    rng = np.random.default_rng(seed)
    v = np.full(PATHS, s2)
    s, out, todo = np.ones(PATHS), {}, sorted(horizons)
    for d in range(int(np.ceil(todo[-1]))):
        z = rng.standard_normal(PATHS // 2)
        z = np.concatenate([z, -z])
        for h in todo:
            if d < h <= d + 1:
                out[h] = s * (1 + np.sqrt(v * (h - d)) / 100 * z)
                out[h] /= out[h].mean()
        s = s * (1 + np.sqrt(v) / 100 * z)
        e = z - lam
        v = w + np.where(e < 0, a1, a2) * v * e * e + b * v
    return out


def one_day(task):
    i, today, s2, par = task
    taus = sorted({round(q["tau"], 1) for q in today})
    sims = {m: simulate(s2[m], par[m], taus, SEED + i) for m in par}
    for q in today:
        h = round(q["tau"], 1)
        for m in par:
            q[m] = float(np.maximum(sims[m][h] - q["K"] / q["F"], 0).mean())
    return today


def implied(p, m, tau):
    g = lambda v: bs(m, v * sqrt(tau / 365)) - p
    return brentq(g, .01, 5) if g(.01) * g(5) < 0 else np.nan


def load():
    with (OUTPUT / "observations.csv").open() as f:
        r = [(q["date"], float(q["value"])) for q in csv.DictReader(f)]
    s = np.array([x for _, x in r])
    return [d for d, _ in r][1:], 100 * (s[1:] / s[:-1] - 1)


def evaluate(first):
    dates, y = load()
    use = np.array([first < d <= SFEgarchM.LAST["BTC"] for d in dates])
    with ProcessPoolExecutor(2) as pool:
        par = {m: r["par"] for _, m, r in pool.map(SFEgarchM.fit, [("BTC", m, y[use]) for m in ("GARCH", "TGARCH")])}
    s2 = {m: np.full(len(y), np.nan) for m in par}
    for m, p in par.items():
        s2[m][use.argmax():] = variances(y[use.argmax():], p)
    pos = {d: i for i, d in enumerate(dates)}
    days, tasks, atm = trades(), [], {}
    for i, (d, o) in enumerate(days.items()):
        previous = atm
        near = defaultdict(list)
        for q in o.values():
            if abs(q["K"] / q["F"] - 1) < .05:
                near[q["tau"] // 1].append(q["iv"])
        atm = {t: np.median(v) for t, v in near.items()}
        if not previous:
            continue
        j, today = pos[d], []
        for q in o.values():
            m = q["K"] / q["F"]
            if q["type"] == "C" and 7 <= q["tau"] <= 90 and .8 <= m <= 1.25 and q["p"] >= .001:
                root = sqrt(q["tau"] / 365)
                q["BS-hist"] = float(bs(m, y[j - 249:j + 1].std() / 100 * sqrt(365) * root))
                q["BS-implied"] = float(bs(m, previous[min(previous, key=lambda t: abs(t - 1 - q["tau"]))] * root))
                today.append(q)
        tasks.append((i, today, {k: v[j] for k, v in s2.items()}, par))
    with ProcessPoolExecutor(5) as pool:
        obs = [q for t in pool.map(one_day, tasks) for q in t]
    M, tau, p = (np.array([f(q) for q in obs]) for f in (lambda q: q["K"] / q["F"], lambda q: q["tau"], lambda q: q["p"]))
    u = {k: np.array([q[k] for q in obs]) / p - 1 for k in METHODS}
    out = {"n": len(obs), "days": len(tasks), "par": par, "cells": {}}
    groups = [((a, m), (tau >= a[0]) & (tau < a[1]) & (M >= m[0]) & (M < m[1] + 1e-9 * (m[1] == 1.25))) for a in MATURITY for m in MONEYNESS] + [("all", M > 0)]
    for g, c in groups:
        out["cells"][g] = {"n": int(c.sum()), **{k: float((v[c] ** 2).mean()) for k, v in u.items()}, **{"bias " + k: float(v[c].mean()) for k, v in u.items()}}
    d = np.array([q["date"] for q in obs])
    for a, b in (("GARCH", "BS-hist"), ("GARCH", "BS-implied"), ("TGARCH", "GARCH"), ("TGARCH", "BS-hist"), ("TGARCH", "BS-implied")):
        x = np.array([(u[a][d == t] ** 2).mean() - (u[b][d == t] ** 2).mean() for t in sorted(set(d))])
        z, n = x - x.mean(), len(x)
        v = z @ z / n + 2 * sum((1 - k / 11) * (z[k:] @ z[:-k]) / n for k in range(1, 11))
        out["t", a, b] = float(x.mean() / sqrt(v / n))
    out["iv"] = {k: np.array([implied(q[k] if k != "market" else q["p"], q["K"] / q["F"], q["tau"]) for q in obs]) for k in ("market", "GARCH", "TGARCH", "BS-hist", "BS-implied")}
    out["M"], out["tau"], out["date"] = M, tau, d
    return out


def figure(r):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 2, figsize=(5.5, 2.8), sharey=True, layout="constrained")
    edges = np.arange(.875, 1.2501, .05)
    for a, (lo, hi) in zip(ax, MATURITY):
        c = (r["tau"] >= lo) & (r["tau"] < hi)
        for k, col in COLOURS.items():
            y = [100 * np.nanmedian(r["iv"][k][c & (r["M"] >= e) & (r["M"] < e + .05)]) for e in edges[:-1]]
            a.plot(edges[:-1] + .025, y, color=col, lw=1.8 if k == "market" else 1.2, ls=":" if k == "BS-hist" else "-", label=k)
        a.set(title=f"{lo} to {hi} days", xlabel="$K/F$", ylim=(25, 50))
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("Implied volatility in %")
    ax[0].legend(frameon=False, fontsize=7, loc="lower left")
    for e in ("pdf", "png"):
        fig.savefig(OUTPUT / f"SFEbtcCalls.{e}", dpi=200, transparent=True, metadata={"CreationDate": None, "ModDate": None} if e == "pdf" else {"Software": None})
    plt.close(fig)


def main():
    out = evaluate(SFEgarchM.FIRST["BTC"])
    out["full"] = evaluate("2018-01-01")
    figure(out)
    with (OUTPUT / "SFEbtcCalls.csv").open("w", newline="") as f:
        c = csv.writer(f)
        columns = ["n", *METHODS, *("bias " + m for m in METHODS)]
        c.writerow(["days", "K/F", *columns])
        for g, q in out["cells"].items():
            c.writerow([*(("all", "all") if g == "all" else (f"{a}-{b}" for a, b in g)), *(round(float(q[k]), 4) for k in columns)])
    return out


if __name__ == "__main__":
    r = main()
    print(r["n"], r["days"])
    for g, c in r["cells"].items():
        print(g, {k: round(v, 3) for k, v in c.items()})
    print({k: round(v, 2) for k, v in r.items() if isinstance(k, tuple)})
    for lo in np.arange(.8, 1.25, .05):
        c = (r["M"] >= lo) & (r["M"] < lo + .05)
        print(round(lo, 2), int(c.sum()), {k: round(float(np.nanmedian(v[c])), 3) for k, v in r["iv"].items()})
