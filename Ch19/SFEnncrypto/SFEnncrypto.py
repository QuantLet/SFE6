"""Trading strategy with neural networks for the eight cryptocurrencies of the fifth edition, continued until 2026 (Section 19.5, Table 19.3, Figures 19.19 and 19.20).

Every 90 days from 4 March 2016 the models forecast for each coin whether its price will rise by more than 5% in the next 90 days; equal
amounts are invested in the coins with a positive signal, otherwise the money is not invested. The models are re-estimated every 360 days
with data known at that time; labels need the prices of the next 90 days, so the last 90 days are not used. A coin without trading volume
(mean below 10000 USD per day in the last 90 days) is not bought. Costs 0.25% of the amount traded.

Author: Daniel Traian Pele
"""
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEnnfit"))
sys.path.insert(0, str(OUTPUT.parent / "SFEvanishing"))
import torch  # noqa: E402

from SFEnnfit import BLUE, GREY, PURPLE, RED, forward, network, pyplot, save, series, train, write  # noqa: E402
from SFEvanishing import lstm, recurrent, start, start_lstm  # noqa: E402

COINS = ("BTC", "DASH", "XRP", "XMR", "LTC", "DOGE", "NXT", "NMC")
START, HORIZON, RISE, COST = np.datetime64("2016-03-04"), 90, .05, .0025
MODELS = ("logistic regression", "feedforward network", "recurrent network", "LSTM")


def logit(y, z):
    return torch.nn.functional.binary_cross_entropy_with_logits(y, z, reduction="none")[..., 0]


def load():
    """Days, prices (last traded price once the volume of a coin has ended) and mean volumes of 90 days."""
    d, a = series(*COINS[:6], "NMC")
    p, v = np.full((len(d), 8), np.nan), np.zeros((len(d), 8))
    for j, c in enumerate(COINS):
        e, s = series(c)
        _, u = series(c, field="volume")
        i = np.searchsorted(d, e)
        p[i, j], v[i, j] = s[:, 0], u[:, 0]
    for t in range(1, len(d)):                                      # quotes without volume are not prices
        stale = ~(v[t] > 0)
        p[t, stale] = p[t - 1, stale]
    c = np.vstack([np.zeros(8), np.cumsum(v, axis=0)])
    m = np.full_like(p, np.nan)
    m[89:] = (c[90:] - c[:-90]) / 90
    return d, p, m


def inputs(p):
    """Sequences of thirty 3-day returns (own, bitcoin, mean of all coins) and eight summary variables for every day and coin."""
    x = np.log(p)
    n = len(p)
    r3 = np.full_like(x, np.nan)
    r3[3:] = x[3:] - x[:-3]
    seq, tab = np.full((n, 8, 30, 3), np.nan), np.full((n, 8, 8), np.nan)
    mean = r3.mean(axis=1)
    r1 = np.vstack([np.zeros(8), np.diff(x, axis=0)])
    for t in range(92, n):
        k = t - 3 * np.arange(29, -1, -1)
        for j in range(8):
            seq[t, j] = np.c_[r3[k, j], r3[k, 0], mean[k]] / .1
        own = [x[t] - x[t - h] for h in (7, 30, 90)]
        allc = [(x[t] - x[t - h]).mean() for h in (30, 90)]
        vol = r1[t - 89:t + 1].std(axis=0)
        tab[t] = np.c_[own[0] / .2, own[1] / .4, own[2] / .8, np.full(8, allc[0] / .4), np.full(8, allc[1] / .8), np.log(np.maximum(vol, 1e-3) / .05), (x[t] - x[t - 89:t + 1].max(axis=0)) / .5, np.full(8, (x[t, 0] - x[t - 90, 0]) / .5)]
    return np.clip(seq, -5, 5), np.clip(tab, -5, 5)


def prepare():
    d, p, vol = load()
    y = np.full_like(p, np.nan)
    y[:-HORIZON] = p[HORIZON:] / p[:-HORIZON] > 1 + RISE
    return d, p, vol, y, *inputs(p)


def fit(model, x, z, members=10, seed=2026, hidden=10):
    if model == "logistic regression":
        return train(x, z, logit, (x.shape[-1], 1), members=2, steps=60, batch=64, rate=.01, seed=seed)
    kind = {"feedforward network": (network, forward), "recurrent network": (start, recurrent), "LSTM": (start_lstm, lstm)}[model]
    return train(x, z, logit, (x.shape[-1], hidden, 1), members=members, steps=30, batch=64, rate=.003, patience=5, model=kind, seed=seed)


def sample(end, seq, tab, y, vol, model):
    """Training sample: every third day, all coins, labels known on day end."""
    t = np.arange(end - HORIZON, 92, -3)[::-1]
    i, j = np.repeat(t, 8), np.tile(np.arange(8), len(t))
    ok = vol[i, j] > 10000
    i, j = i[ok], j[ok]
    return (tab if model in MODELS[:2] else seq)[i, j], y[i, j][:, None]


def task(a):
    model, end, last = a                                            # estimate on day end, forecast until day last
    d, p, vol, y, seq, tab = prepare()
    g = fit(model, *sample(end, seq, tab, y, vol, model))
    t = np.arange(end, last)
    out = g((tab if model in MODELS[:2] else seq)[t].reshape(-1, *((tab if model in MODELS[:2] else seq).shape[2:])))
    return model, end, (1 / (1 + np.exp(-out))).mean(axis=0)[:, 0].reshape(len(t), 8)


def selection(model):
    """Forty networks estimated with the data until March 2016: accuracy in the following year and in the year after it."""
    d, p, vol, y, seq, tab = prepare()
    s = int(np.searchsorted(d, START))
    x = tab if model in MODELS[:2] else seq
    acc = []
    for h in (3, 5, 10, 20):
        g = fit(model, *sample(s, seq, tab, y, vol, model), members=10, seed=h, hidden=h)
        acc.append(np.array([((g(x[a:a + 365].reshape(-1, *x.shape[2:]))[..., 0] > 0) == (y[a:a + 365].ravel() > .5)).mean(axis=1) for a in (s, s + 365)]).T)
    return model, np.concatenate(acc)


def main():
    from concurrent.futures import ProcessPoolExecutor
    plt = pyplot()
    d, p, vol, y, seq, tab = prepare()
    s, n = int(np.searchsorted(d, START)), len(d)
    form = np.arange(s, n - HORIZON, HORIZON)                       # days on which the portfolios are formed
    ends = np.arange(s, form[-1] + 1, 4 * HORIZON)
    with ProcessPoolExecutor(max_workers=8) as pool:
        sel = pool.map(selection, ("LSTM", "feedforward network"))
        res = pool.map(task, [(m, e, min(e + 4 * HORIZON, n - HORIZON)) for m in reversed(MODELS) for e in ends])
        prob = {m: np.full((n, 8), np.nan) for m in MODELS}
        for m, e, q in res:
            prob[m][e:e + len(q)] = q
        sel = dict(sel)
    traded = vol > 10000
    gross = p[form + HORIZON] / p[form]
    signal = {m: (prob[m][form] > .5) & traded[form] for m in MODELS}
    up = y[form] > .5
    signal["last 90 days"] = (p[form] / p[form - HORIZON] > 1 + RISE) & traded[form]
    signal["always yes"] = traded[form].copy()
    out, rows, wealth = {"n": len(form), "last": str(d[form[-1] + HORIZON]), "rise": float(up[traded[form]].mean()), "n_forecasts": int(traded[form].sum()),
                         "coins_end": int(traded[form[-1]].sum())}, [], {}

    def performance(w):
        """Wealth after each quarter for the weights w (rest not invested), rebalanced on the day of formation, with costs."""
        v, path, old = 1., [1.], np.zeros(8)
        for k in range(len(form)):
            v *= 1 - COST * abs(w[k] - old).sum()
            g = 1 + w[k] @ (gross[k] - 1)
            v, old = v * g, w[k] * gross[k] / g
            path.append(v)
        path = np.array(path)
        r = np.log(path[1:] / path[:-1])
        years = len(form) * HORIZON / 365.25
        return path, {"growth": float(100 * (path[-1] ** (1 / years) - 1)), "sharpe": float((path[1:] / path[:-1] - 1).mean() / (path[1:] / path[:-1] - 1).std(ddof=1) * np.sqrt(365.25 / HORIZON)),
                      "drawdown": float(100 * (1 - (path / np.maximum.accumulate(path)).min())), "first_year": float(100 * (path[4] - 1)), "returns": r}
    allocation = {m: v / np.maximum(v.sum(axis=1, keepdims=True), 1) for m, v in signal.items()}
    allocation["bitcoin"] = np.tile(np.eye(8)[0], (len(form), 1))
    for m, w in allocation.items():
        wealth[m], q = performance(w)
        q["invested"] = float(w.sum(axis=1).mean() * 100)
        if m in signal:
            c = signal[m][traded[form]] == up[traded[form]]
            t1 = traded[form] & (np.arange(len(form)) < 4)[:, None]
            q["accuracy"], q["accuracy_first"] = float(100 * c.mean()), float(100 * (signal[m] == up)[t1].mean())
            q["precision"] = float(100 * up[signal[m]].mean())
        out[m] = q
    base = out["always yes"]["returns"]
    for m in allocation:
        diff = out[m]["returns"] - base
        out[m]["t"] = float(diff.mean() / diff.std(ddof=1) * np.sqrt(len(diff))) if diff.any() else np.nan
        out[m]["better"] = int((diff > 0).sum())
        rows.append((m, *(out[m].get(k, np.nan) for k in ("accuracy", "precision", "invested", "growth", "sharpe", "drawdown", "first_year", "t", "better"))))
        del out[m]["returns"]
    write(OUTPUT / "SFEnncrypto.csv", ["strategy", "accuracy", "precision", "invested", "growth_pa", "sharpe", "drawdown", "first_year", "t_against_all_coins", "better_quarters"], rows)
    a = np.concatenate([sel["LSTM"], sel["feedforward network"]])
    b = int(np.argmax(a[:, 0]))
    out["selection"] = {"mean_first": float(100 * a[:, 0].mean()), "best_first": float(100 * a[b, 0]), "best_second": float(100 * a[b, 1]), "mean_second": float(100 * a[:, 1].mean()),
                        "corr": float(np.corrcoef(a.T)[0, 1]), "yes_first": float(100 * np.nanmean(y[s:s + 365])), "yes_second": float(100 * np.nanmean(y[s + 365:s + 730])), "min_first": float(100 * a[:, 0].min())}
    write(OUTPUT / "selection.csv", ["network", "accuracy_first_year", "accuracy_second_year"], [(i, float(u), float(v)) for i, (u, v) in enumerate(a)])
    out["year"] = {str(d[f].astype("datetime64[Y]")): float(100 * up[form == f].mean()) for f in form[::4]}
    fig, ax = plt.subplots(figsize=(6.2, 2.8), layout="constrained")
    days = d[np.r_[form, form[-1] + HORIZON]]
    for m, c, l in (("always yes", GREY, "-"), ("bitcoin", GREY, "--"), ("feedforward network", BLUE, "-"), ("LSTM", RED, "-"), ("last 90 days", PURPLE, "-.")):
        ax.semilogy(days, wealth[m], l, color=c, lw=1.3, label={"always yes": "all coins"}.get(m, m))
    ax.set_ylabel("wealth")
    ax.legend(frameon=False, fontsize=8, ncols=2)
    save(fig, OUTPUT / "SFEnncrypto1")
    fig, ax = plt.subplots(figsize=(3.6, 2.9), layout="constrained")
    for m, c, k in (("LSTM", RED, "o"), ("feedforward network", BLUE, "^")):
        ax.plot(100 * sel[m][:, 0], 100 * sel[m][:, 1], k, color=c, ms=3.5, label=m)
    ax.plot(100 * a[b, 0], 100 * a[b, 1], "s", mfc="none", color="black", ms=9)
    ax.axhline(50, color=GREY, ls=":", lw=.7)
    ax.set(xlabel="correct in % in the first year", ylabel="correct in % in the second year")
    ax.legend(frameon=False, fontsize=8)
    save(fig, OUTPUT / "SFEnncrypto2")
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
