"""Long memory of the realised volatility of bitcoin and forecasts (Section 14.7.2, Table 14.9, Figure 14.6).

Logarithm of the daily realised variance, sum of the squared 5-minute returns of BTC/USDT, 3 January 2018 - 30 November 2026 (Binance,
see the Quantlet SFEharRV of Chapter 13). Autocorrelations with the hyperbolic decay implied by the estimated d; GPH and local
Whittle estimates. Forecasts of the mean of the next h = 1, 5, 22 values with a moving window of 1000 days, re-estimated every 20 days:
  ARFIMA   ARFIMA(p,d,q) with p, q <= 1 chosen by the BIC in the first window, conditional sum of squares
  HAR      regression on the last value and the means of 5 and 22 days         AR      AR(p), p <= 10 by BIC in every window
  RW       last value                                                          MEAN    mean of the window
The mean level of every weekday in the estimation window is removed first (weekends are calm) and added to all forecasts.
Mean squared errors relative to HAR and Diebold-Mariano statistics (Newey-West, h + 4 lags).

Author: Daniel Traian Pele
"""
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter

OUTPUT = Path(__file__).resolve().parent
WINDOW, STEP, HORIZONS, LAGS = 1000, 20, (1, 5, 22), 250


def acf(x, m):
    z = x - x.mean()
    return np.array([z[k:] @ z[:len(z) - k] for k in range(m + 1)]) / (z @ z)


def periodogram(x):
    """x: (T, series). Fourier frequencies and ordinates j = 1,...,[T/2]."""
    T = len(x)
    I = np.abs(np.fft.rfft(x - x.mean(0), axis=0)[1:T // 2 + 1]) ** 2 / (2 * np.pi * T)
    return 2 * np.pi * np.arange(1, T // 2 + 1) / T, I


def gph(lam, I, m):
    """Log-periodogram regression of Geweke and Porter-Hudak; asymptotic standard error pi/sqrt(24 m)."""
    X = np.log(4 * np.sin(lam[:m] / 2) ** 2)
    z = X - X.mean()
    return -(z @ np.log(I[:m])) / (z @ z)


def gsp(lam, I, m):
    """Local Whittle estimator of Robinson; asymptotic standard error 1/(2 sqrt(m)). Golden section on (-0.5, 1)."""
    l, I = np.log(lam[:m])[:, None], I[:m]
    R = lambda d: np.log(np.mean(I * np.exp(2 * d * l), axis=0)) - 2 * d * l.mean()
    a, b, g = np.full(I.shape[1], -.5), np.full(I.shape[1], 1.), (5 ** .5 - 1) / 2
    for _ in range(40):
        c, e = b - g * (b - a), a + g * (b - a)
        left = R(c) < R(e)
        a, b = np.where(left, a, c), np.where(left, e, b)
    return (a + b) / 2


def newey_west(x, lags):
    z, n = x - x.mean(), len(x)
    return (z @ z + 2 * sum((1 - k / (lags + 1)) * (z[k:] @ z[:-k]) for k in range(1, lags + 1))) / n


def pi_weights(p, order, n):
    """AR(infinity) polynomial of (1 - a L)(1 - L)^d/(1 + b L)."""
    d = p[0]
    a, b = p[1] if order[0] else 0., p[-1] if order[1] else 0.
    k = np.arange(1., n)
    return lfilter([1., -a], [1., b], np.r_[1., np.cumprod((k - 1 - d) / k)])


def css(p, order, z):
    if not -.49 < p[0] < .99 or np.any(np.abs(p[1:]) > .98):
        return 1e10
    n = 1 << (2 * len(z)).bit_length()
    e = np.fft.irfft(np.fft.rfft(z, n) * np.fft.rfft(pi_weights(p, order, len(z)), n), n)[:len(z)]
    return len(z) * np.log(e[50:] @ e[50:] / (len(z) - 50))


def arfima(task):
    z, order = task
    fits = [minimize(css, s[:1 + sum(order)], (order, z), method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-6}) for s in ([.4, 0., 0.], [.4, .3, -.3], [.4, -.3, .3])]
    r = min(fits, key=lambda r: r.fun)
    return [float(v) for v in r.x], float(r.fun)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.dates import DateFormatter, YearLocator
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    with (OUTPUT / "observations.csv").open() as f:
        rows = list(csv.DictReader(f))[1:]
    x, n = np.log(1e4 * np.array([float(r["realised_variance_5min"]) for r in rows])), len(rows)
    wd = np.array([(np.datetime64(r["date"], "D").astype(int) + 3) % 7 for r in rows])      # 0 = Monday
    raw = x
    week = lambda v, w: np.array([v[w == k].mean() for k in range(7)]) - v.mean()
    x = raw - week(raw, wd)[wd]
    lam, I = periodogram(x[:, None])
    out = {"weekday": [float(v) for v in week(raw, wd)], "n": n, "skew": float(np.mean(((x - x.mean()) / x.std()) ** 3)), "kurt": float(np.mean(((x - x.mean()) / x.std()) ** 4))}
    for b in (.5, .6, .7, .8):
        m = int(n ** b)
        out["d", b] = {"m": m, "gph": float(gph(lam, I, m)[0]), "gsp": float(gsp(lam, I, m)[0]), "se_gph": float(np.pi / np.sqrt(24 * m)), "se_gsp": float(.5 / np.sqrt(m))}
    r = acf(x, LAGS)
    orders = [(p, q) for p in (0, 1) for q in (0, 1)]
    adj = {j: raw - week(raw[j - WINDOW:j], wd[j - WINDOW:j])[wd] for j in range(WINDOW, n, STEP)}    # uses the window only
    z0 = adj[WINDOW][:WINDOW] - adj[WINDOW][:WINDOW].mean()
    bic = {o: arfima((z0, o))[1] + (1 + sum(o)) * np.log(WINDOW) for o in orders}
    order = min(bic, key=bic.get)
    ends = list(range(WINDOW, n, STEP))
    with ProcessPoolExecutor(4) as pool:
        est = [p for p, _ in pool.map(arfima, [(adj[j][j - WINDOW:j] - adj[j][j - WINDOW:j].mean(), order) for j in ends], chunksize=5)]
        full = pool.submit(arfima, (x - x.mean(), order)).result()[0]
    out["order"], out["full"], out["d_range"] = order, full, (min(p[0] for p in est), max(p[0] for p in est))
    H = max(HORIZONS)
    fc = {k: np.full((n, H), np.nan) for k in ("ARFIMA", "AR", "RW", "MEAN")}
    plag = []
    for j, p in zip(ends, est):
        v = adj[j]
        w = v[j - WINDOW:j]
        mu, k = w.mean(), np.arange(j, min(j + STEP, n))
        pi = -pi_weights(p, order, WINDOW + 1)[1:]
        # AR(p) by BIC on common observations
        z = w - mu
        X = np.column_stack([z[10 - i:WINDOW - i] for i in range(1, 11)])
        fits = [np.linalg.lstsq(X[:, :q], z[10:], rcond=None)[0] for q in range(1, 11)]
        crit = [990 * np.log(np.mean((z[10:] - X[:, :q] @ b) ** 2)) + q * np.log(990) for q, b in enumerate(fits, 1)]
        ar = fits[int(np.argmin(crit))]
        plag.append(len(ar))
        for t in k:
            for name, c in (("ARFIMA", pi), ("AR", ar)):
                h = np.r_[v[t - WINDOW:t] - mu, np.zeros(H)]
                for s in range(H):
                    h[WINDOW + s] = c @ h[WINDOW + s - 1::-1][:len(c)] if s or WINDOW > len(c) else c @ h[WINDOW - 1::-1]
                fc[name][t] = mu + h[WINDOW:]
            fc["RW"][t], fc["MEAN"][t] = v[t - 1], mu
    X = lambda t, v, c: np.column_stack([np.ones(len(t)), v[t - 1], (c[t] - c[t - 5]) / 5, (c[t] - c[t - 22]) / 22])
    table = []
    for h in HORIZONS:
        t = np.arange(WINDOW, n - h + 1)
        target = np.empty(len(t))                        # raw mean minus the weekday levels of the window
        f = {k: np.cumsum(v, axis=1)[t, h - 1] / h for k, v in fc.items()}
        f["HAR"] = np.empty(len(t))
        for j in range(WINDOW, n - h + 1, STEP):
            u, k = np.arange(j - WINDOW + 22, j - h + 1), np.arange(j, min(j + STEP, n - h + 1))
            v = adj[j]
            c = np.r_[0., np.cumsum(v)]
            b, *_ = np.linalg.lstsq(X(u, v, c), (c[u + h] - c[u]) / h, rcond=None)
            f["HAR"][k - WINDOW] = X(k, v, c) @ b
            target[k - WINDOW] = (c[k + h] - c[k]) / h
        e = {k: (target - v) ** 2 for k, v in f.items()}
        for k in e:
            g = e[k] - e["HAR"]
            res = {"mse": float(e[k].mean()), "ratio": float(e[k].mean() / e["HAR"].mean()), "dm": float(g.mean() / np.sqrt(newey_west(g, h + 4) / len(g))) if k != "HAR" else np.nan,
                   "r2": float(1 - e[k].mean() / np.mean((target - target.mean()) ** 2)), "n": len(t)}
            out[h, k] = res
            table.append([h, k, len(t), *(round(res[q], 6) for q in ("mse", "ratio", "dm", "r2"))])
    out["ar_order"] = (min(plag), int(np.median(plag)), max(plag))
    k = np.arange(1, LAGS + 1)
    fig, ax = plt.subplots(1, 2, figsize=(5.5, 2.7), layout="constrained")
    ax[0].plot(np.array([q["date"] for q in rows]).astype("datetime64[D]"), raw, color="#0057D9", lw=.5)
    ax[0].set(ylabel=r"$\log RV_t$")
    ax[0].xaxis.set_major_locator(YearLocator(2))
    ax[0].xaxis.set_major_formatter(DateFormatter("%Y"))
    ax[1].plot(k, r[1:], color="#0057D9", lw=1.2, label="log $RV_t$")
    ax[1].plot(k, r[1] ** k, color="#BA007C", lw=1, ls=":", label="exponential decay")
    ax[1].axhline(0, color="black", lw=.6)
    ax[1].set(xlabel="Lag $k$ in days", ylabel=r"$\widehat\rho_k$", ylim=(-.1, 1))
    ax[1].legend(frameon=False, fontsize=7)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    for e in ("pdf", "png"):
        fig.savefig(OUTPUT / f"SFElmRV.{e}", dpi=200, transparent=True, metadata={"CreationDate": None, "ModDate": None} if e == "pdf" else {"Software": None})
    plt.close(fig)
    out["acf"] = {q: float(r[q]) for q in (1, 10, 50, 100, 250)}
    with (OUTPUT / "SFElmRV.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["horizon", "model", "forecasts", "mse", "mse_relative_to_HAR", "dm", "R2_out_of_sample"])
        w.writerows(table)
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
