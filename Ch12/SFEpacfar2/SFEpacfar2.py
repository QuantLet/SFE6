"""Partial autocorrelation function of four AR(2) processes (Section 12.4, Figure 12.5).

Lines: theoretical PACF from the MA(infinity) weights and the Durbin-Levinson recursion. Dots: sample PACF of one simulated path of length
n = 1000 (seed 2026, burn-in 500, e_t i.i.d. N(0,1)). Dashed: approximate 95% bounds +-1.96/sqrt(n) for white noise.
Sign convention of the book: X_t = a_1 X_{t-1} + ... + b_1 e_{t-1} + ... + e_t.

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

OUTPUT = Path(__file__).resolve().parent
NAME = "SFEpacfar2"
N, BURN, SEED, LAGS = 1000, 500, 2026, 20
CASES = (((.5, .4), ()), ((.9, -.4), ()), ((-.4, .5), ()), ((-.5, -.9), ()))  # (AR coefficients, MA coefficients)


def check_roots(ar, ma):
    """All roots of alpha(z) and beta(z) must lie outside the unit circle."""
    for c in ([1.] + [-a for a in ar], [1.] + list(ma)):
        assert len(c) == 1 or np.all(np.abs(np.roots(c[::-1])) > 1), (ar, ma)


def theoretical_acf(ar, ma, lags, terms=2000):
    impulse = np.zeros(terms)
    impulse[0] = 1.
    psi = lfilter(np.r_[1., ma], np.r_[1., [-a for a in ar]], impulse)
    gamma = np.array([psi[:terms - k] @ psi[k:] for k in range(lags + 1)])
    return gamma / gamma[0]


def sample_acf(x, lags):
    z = x - x.mean()
    return np.array([z[k:] @ z[:len(z) - k] for k in range(lags + 1)]) / (z @ z)


def pacf(rho):
    """Durbin-Levinson recursion: phi_kk for k = 1, ..., len(rho) - 1."""
    phi, out = np.array([rho[1]]), [rho[1]]
    for k in range(2, len(rho)):
        last = (rho[k] - phi @ rho[k - 1:0:-1]) / (1 - phi @ rho[1:k])
        phi = np.r_[phi - last * phi[::-1], last]
        out.append(last)
    return np.array(out)


def label(ar, ma):
    s, c = (r"\alpha", ar) if ar else (r"\beta", ma)
    return "$" + r",\ ".join(rf"{s}_{i}={v:g}" if len(c) > 1 else rf"{s}={v:g}" for i, v in enumerate(c, 1)) + "$"


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    rng = np.random.default_rng(SEED)
    k = np.arange(1, LAGS + 1)
    rows = (len(CASES) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(5.5, 2.1 * rows + .3), sharex=True, sharey=True, layout="constrained")
    columns, theory = {}, []
    for ax, (ar, ma) in zip(axes.flat, CASES):
        check_roots(ar, ma)
        e = rng.standard_normal(N + BURN)
        x = lfilter(np.r_[1., ma], np.r_[1., [-a for a in ar]], e)[BURN:]
        rho, rho_hat = theoretical_acf(ar, ma, LAGS), sample_acf(x, LAGS)
        t, s = pacf(rho), pacf(rho_hat)
        ax.spines[["top", "right"]].set_visible(False)
        ax.axhline(0, color="black", lw=.5)
        for sign in (-1, 1):
            ax.axhline(sign * 1.96 / N ** .5, color="gray", lw=.6, ls="--")
        ax.vlines(k, 0, t, color="#0057D9", lw=1.6, label="theoretical")
        ax.plot(k, s, "o", color="#E84A00", ms=2.8, label=f"sample, $n={N}$")
        ax.set_title(label(ar, ma), fontsize=9)
        ax.set_ylim(-1.05, 1.05)
        tag = "_".join(f"{v:g}" for v in ar + ma)
        columns["theory_" + tag], columns["sample_" + tag] = t, s
        theory.append(t)
    for ax in axes[-1] if rows > 1 else axes:
        ax.set_xlabel("Order $k$")
    for ax in axes[:, 0] if rows > 1 else axes[:1]:
        ax.set_ylabel("$\\phi_{kk}$")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False, fontsize=7.5)
    fig.savefig(OUTPUT / (NAME + ".pdf"), transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / (NAME + ".png"), dpi=180, transparent=True)
    plt.close(fig)
    with (OUTPUT / (NAME + ".csv")).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lag"] + list(columns))
        for i in range(LAGS):
            w.writerow([i + 1] + [round(float(c[i]), 6) for c in columns.values()])
    return {"cases": CASES, "theory": theory, "max_error": max(float(np.max(np.abs(columns[c] - columns[c.replace("sample", "theory")])))
                                                             for c in columns if c.startswith("sample"))}


if __name__ == "__main__":
    print(main())
