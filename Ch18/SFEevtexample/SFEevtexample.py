"""Illustration of block maxima and of excesses over a threshold with 60 daily losses of the portfolio in 2020 (Section 18.3,
Figures 18.5 and 18.10).

Author: Daniel Traian Pele
"""
import sys
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEclose"))
from SFEclose import losses, pyplot, save  # noqa: E402

N, U = 10, 3.


def main():
    plt = pyplot()
    d, x = losses()
    i = int(np.searchsorted(d, np.datetime64("2020-02-03")))
    x, t = x[i:i + 60], np.arange(1, 61)
    m = x.reshape(-1, N)
    top = np.arange(len(m)) * N + m.argmax(axis=1)
    fig, ax = plt.subplots(figsize=(5.8, 2.6), layout="constrained")
    ax.vlines(t, 0, x, color="#7A7A7A", lw=1)
    ax.plot(t[top], x[top], "o", color="#0057D9", ms=5)
    for b in range(N, 60, N):
        ax.axvline(b + .5, color="#7A7A7A", lw=.6, ls=":")
    ax.axhline(0, color="black", lw=.6)
    ax.set(xlabel="trading day from 3 February 2020", ylabel="loss in %")
    save(fig, OUTPUT / "SFEevtexample1")
    fig, ax = plt.subplots(figsize=(5.8, 2.6), layout="constrained")
    e = x > U
    ax.vlines(t, 0, np.minimum(x, U), color="#7A7A7A", lw=1)
    ax.vlines(t[e], U, x[e], color="#0057D9", lw=1.6)
    ax.plot(t[e], x[e], "o", color="#0057D9", ms=4)
    ax.axhline(U, color="#E84A00", lw=1)
    ax.text(60.5, U, "$u$", color="#E84A00", va="center")
    ax.axhline(0, color="black", lw=.6)
    ax.set(xlabel="trading day from 3 February 2020", ylabel="loss in %")
    save(fig, OUTPUT / "SFEevtexample2")
    return {"exceed": int(e.sum()), "first": int(t[e][0]), "last": int(t[e][-1]), "blocks": int(e.reshape(-1, N).any(axis=1).sum()), "max": float(x.max())}


if __name__ == "__main__":
    print(main())
