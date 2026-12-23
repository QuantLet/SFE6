"""Size of the portmanteau statistics at the 5% level (Section 12.6, Table 12.1).

Q_m (Box and Pierce, 1970), Q*_m (Ljung and Box, 1978) and a version robust to conditional heteroscedasticity in the
spirit of Lobato, Nankervis and Savin (2001), in which n rho_j^2 is divided by the estimated asymptotic variance
n sum z_t^2 z_{t-j}^2 / (sum z_t^2)^2. The data are white noise: i.i.d. N(0,1) or GARCH(1,1) with
omega = 0.05, alpha = 0.10, beta = 0.85 and normal innovations. R = 10000 paths, burn-in 500, seed 2026.

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np
from scipy.stats import chi2

OUTPUT = Path(__file__).resolve().parent
R, BURN, SEED, SIZES, ORDERS = 10000, 500, 2026, (50, 100, 1000), (10, 20)
OMEGA, ALPHA, BETA = .05, .10, .85


def garch(rng, n):
    z = rng.standard_normal((n + BURN, R))
    s2, out = np.full(R, OMEGA / (1 - ALPHA - BETA)), np.empty((n, R))
    for t in range(n + BURN):
        x = np.sqrt(s2) * z[t]
        if t >= BURN:
            out[t - BURN] = x
        s2 = OMEGA + ALPHA * x * x + BETA * s2
    return out


def statistics(x, mmax):
    n = len(x)
    z = x - x.mean(0)
    z2 = z * z
    s = z2.sum(0)
    q, qs, qr = [], [], []
    for j in range(1, mmax + 1):
        r2 = ((z[j:] * z[:-j]).sum(0) / s) ** 2
        q.append(n * r2)
        qs.append(n * (n + 2) / (n - j) * r2)
        qr.append(r2 * s ** 2 / (z2[j:] * z2[:-j]).sum(0))
    return [np.cumsum(a, axis=0) for a in (q, qs, qr)]


def main():
    rng = np.random.default_rng(SEED)
    out = {}
    for noise in ("iid", "garch"):
        for n in SIZES:
            x = rng.standard_normal((n, R)) if noise == "iid" else garch(rng, n)
            stats = statistics(x, max(ORDERS))
            for m in ORDERS:
                out[noise, n, m] = tuple(float(np.mean(s[m - 1] > chi2.ppf(.95, m))) for s in stats)
    with (OUTPUT / "SFEportmanteau.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["noise", "n", "m", "box_pierce", "ljung_box", "robust"])
        w.writerows([*k, *v] for k, v in out.items())
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
