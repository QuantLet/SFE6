"""Stability of the principal components of implied volatilities (Section 20.3, Table 20.4, Figure 20.4).

Tests of equal eigenvalues in two halves of the sample: log ratio of the eigenvalues divided by its standard error,
  normal      variance 2/(m-1) in each half (independent normal differences)
  kurtosis    variance (2 + excess kurtosis of the component)/(m-1) in each half
  bootstrap   standard errors from a stationary bootstrap in each half, mean block length 20 days
Rolling window of 250 days for the figure.

Author: Daniel Traian Pele
"""
import sys
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEVolaPCA"))
from scipy.stats import kurtosis  # noqa: E402

from SFEVolaPCA import BLUE, GREY, PINK, RED, pca, pyplot, save, vdax, vix, write  # noqa: E402

SEED, B, BLOCK, WINDOW = 2026, 2000, 20, 250


def bootstrap(d, rng):
    """Standard errors of the logs of the first two eigenvalues, stationary bootstrap."""
    m, out = len(d), np.empty((B, 2))
    for b in range(B):
        new = rng.random(m) < 1 / BLOCK
        new[0] = True
        start = rng.integers(m, size=m)
        pos = np.arange(m)
        last = np.maximum.accumulate(np.where(new, pos, 0))
        idx = (start[last] + pos - last) % m
        out[b] = np.log(np.linalg.eigvalsh(np.cov(d[idx], rowvar=False))[::-1][:2])
    return out.std(axis=0)


def compare(a, b, rng):
    r = [(*pca(d), d) for d in (a, b)]
    var = np.zeros((3, 2))
    for lam, g, d in r:
        y = (d - d.mean(axis=0)) @ g[:, :2]
        var += np.array([np.full(2, 2 / (len(d) - 1)), (2 + kurtosis(y, axis=0)) / (len(d) - 1), bootstrap(d, rng) ** 2])
    diff = np.log(r[1][0][:2] / r[0][0][:2])
    P = r[0][1][:, :2].T @ r[1][1][:, :2]
    angle = float(np.degrees(np.arccos(np.clip(np.linalg.svd(P)[1].min(), 0, 1))))       # largest angle between the planes
    return {"m": (len(a), len(b)), "diff": diff, "z": diff / np.sqrt(var), "se": np.sqrt(var), "share": [100 * q[0][:2].sum() / q[0].sum() for q in r], "share1": [100 * q[0][0] / q[0].sum() for q in r],
            "angle": angle, "angle1": float(np.degrees(np.arccos(min(1, abs(P[0, 0])))))}


def main():
    plt, rng = pyplot(), np.random.default_rng(SEED)
    old, (day, x, _, _) = vdax(), vix()
    sets = {}
    for name, d in (("VDAX", np.diff(old, axis=0)), ("VDAX, logs", np.diff(np.log(old), axis=0)), ("VIX", np.diff(x, axis=0)), ("VIX, logs", np.diff(np.log(x), axis=0))):
        h = len(d) // 2
        sets[name] = compare(d[:h], d[-h:], rng)
    rows = [(n, k + 1, float(o["diff"][k]), *(float(o["z"][i, k]) for i in range(3))) for n, o in sets.items() for k in range(2)]
    write(OUTPUT / "SFEvolaStability.csv", ["data", "component", "log_ratio", "z_normal", "z_kurtosis", "z_bootstrap"], rows)
    roll, full = [], pca(np.diff(np.log(x), axis=0))[1]
    d = np.diff(np.log(x), axis=0)
    for t in range(WINDOW, len(d) + 1):
        lam, g = pca(d[t - WINDOW:t])
        roll.append((lam[0] / lam.sum(), lam[:2].sum() / lam.sum(), np.sqrt(lam[0] * 252), abs(g[:, 0] @ full[:, 0])))
    roll, dates = np.array(roll), day[WINDOW:]
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.6), layout="constrained")
    ax[0].plot(dates, 100 * roll[:, 0], color=BLUE, lw=1, label="first component")
    ax[0].plot(dates, 100 * roll[:, 1], "--", color=RED, lw=1, label="first two components")
    ax[0].set(ylabel="share of the variance in %", ylim=(85, 100))
    ax[0].legend(frameon=False, fontsize=8, loc="lower left")
    ax[1].plot(dates, 100 * roll[:, 2], color=PINK, lw=1)
    ax[1].set(ylabel="st. dev. of the first component", ylim=(0, None))
    for a in ax:
        a.xaxis.set_major_locator(plt.matplotlib.dates.YearLocator(4))
        a.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%Y"))
    save(fig, OUTPUT / "SFEvolaStability")
    q = pca(d)
    sets["roll"] = {"share1": (100 * roll[:, 0].min(), 100 * roll[:, 0].max()), "share2": (100 * roll[:, 1].min(), 100 * roll[:, 1].max()), "sd": (100 * roll[:, 2].min(), 100 * roll[:, 2].max()),
                    "angle_max": float(np.degrees(np.arccos(roll[:, 3].min()))), "kurtosis": kurtosis((d - d.mean(axis=0)) @ q[1][:, :2], axis=0)}
    return sets


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
