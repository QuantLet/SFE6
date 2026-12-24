"""Direct and residual-based estimators of the conditional variance in a simulation (Section 15.2, Table 15.1).

Y_t = f(Y_{t-1}) + s(Y_{t-1}) xi_t with f(x) = sin(2x), v(x) = s^2(x) = 0.2 + 0.1 x^2 and standard normal xi_t; n = 2000, 2000
replications, quartic kernel, h = 0.4 for both regressions. Theory: bias h^2 mu_2(K)/2 {v'' + 2 f'^2} (direct) and
h^2 mu_2(K)/2 v'' (residuals), standard deviation {2 v^2 ||K||^2 / (n h gamma)}^(1/2).

Author: Daniel Traian Pele
"""
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent

N, REPLICATIONS, H, SEED = 2000, 2000, .4, 2026
POINTS = np.array([-1., -.5, 0., .5, 1.])


def kernel(u):
    """Quartic kernel."""
    return 15 / 16 * np.clip(1 - u * u, 0, None) ** 2


def local_linear(x, y, grid, h):
    """Local linear estimate at the grid points (first component of the weighted least squares solution)."""
    out = np.empty(len(grid))
    for i, g in enumerate(grid):
        use = np.abs(x - g) < h
        d, z = x[use] - g, y[use]
        k = kernel(d / h)
        s0, s1, s2 = k.sum(), k @ d, k @ (d * d)
        out[i] = (s2 * (k @ z) - s1 * (k @ (d * z))) / (s0 * s2 - s1 * s1)
    return out


def v(x):
    return .2 + .1 * x * x


def batch(seed, count=250):
    rng = np.random.default_rng([SEED, seed])
    y = np.zeros((N + 101, count))
    for t in range(1, len(y)):
        y[t] = np.sin(2 * y[t - 1]) + np.sqrt(v(y[t - 1])) * rng.standard_normal(count)
    y = y[100:]
    out = np.empty((count, 2, len(POINTS)))
    for r in range(count):
        a, b = y[:-1, r], y[1:, r]
        grid = np.linspace(a.min(), a.max(), 121)[1:-1]
        with np.errstate(all="ignore"):
            f = local_linear(a, b, grid, H)
        ok = np.isfinite(f)
        z2 = (b - np.interp(a, grid[ok], f[ok])) ** 2
        out[r, 0] = local_linear(a, b * b, POINTS, H) - local_linear(a, b, POINTS, H) ** 2
        out[r, 1] = local_linear(a, z2, POINTS, H)
    density = np.array([(np.abs(y - x) < .05).mean() / .1 for x in POINTS])
    return out, density


def main():
    with ProcessPoolExecutor(4) as pool:
        parts = list(pool.map(batch, range(REPLICATIONS // 250)))
    est = np.concatenate([p[0] for p in parts])
    gamma = np.mean([p[1] for p in parts], 0)
    mu2, k2 = 1 / 7, 5 / 7
    rows, out = [], {}
    for i, x in enumerate(POINTS):
        slope = 2 * np.cos(2 * x)
        e = est[:, :, i] - v(x)
        r = {"v": v(x), "bias_direct": e[:, 0].mean(), "theory_direct": H ** 2 * mu2 / 2 * (.2 + 2 * slope ** 2), "rmse_direct": np.sqrt((e[:, 0] ** 2).mean()),
             "bias_residual": e[:, 1].mean(), "theory_residual": H ** 2 * mu2 / 2 * .2, "rmse_residual": np.sqrt((e[:, 1] ** 2).mean()),
             "sd_direct": e[:, 0].std(), "sd_residual": e[:, 1].std(), "theory_sd": np.sqrt(2 * v(x) ** 2 * k2 / (N * H * gamma[i]))}
        out[float(x)] = {k: float(q) for k, q in r.items()}
        rows.append([x, *(round(float(q), 5) for q in r.values())])
    with (OUTPUT / "SFElpCompare.csv").open("w", newline="") as f:
        c = csv.writer(f)
        c.writerow(["x", *r])
        c.writerows(rows)
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
