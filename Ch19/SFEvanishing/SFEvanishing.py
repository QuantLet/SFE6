"""Vanishing and exploding gradients: norm of the derivative of the state with respect to earlier states, and a memory task that a simple
recurrent network and an LSTM network learn from data (Section 19.4, Figure 19.16).

Memory task: the first of k + 1 inputs is +1 or -1, the others are N(0, 0.25); the network has to return the sign of the first input after
the last one. 16 state units, 8 networks per case, 500 steps of Adam with 64 new sequences each, gradient norm clipped at 1.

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
import torch  # noqa: E402

from SFEnnfit import BLUE, GREY, PURPLE, RED, pyplot, save, write  # noqa: E402

N, LAGS = 32, (5, 10, 20, 40, 80)
CASES = {"RNN, scale 0.7": (1, .7, 0.), "RNN, scale 1.1": (1, 1.1, 0.), "LSTM, forget bias 1": (4, 1., 1.), "LSTM, forget bias 5": (4, 1., 5.)}


def recurrent(par, x):
    """Last output of simple recurrent networks; x (members, B, L, p)."""
    w0, w, b, v, c = par
    h = torch.zeros(x.shape[0], x.shape[1], w.shape[1])
    for t in range(x.shape[2]):
        h = torch.tanh(x[:, :, t] @ w0 + h @ w + b)
    return h @ v + c


def lstm(par, x):
    """Last output of LSTM networks; the gates and the candidate are computed jointly."""
    w0, w, b, v, c = par
    n = w.shape[1]
    h = s = torch.zeros(x.shape[0], x.shape[1], n)
    for t in range(x.shape[2]):
        f, i, o, g = (x[:, :, t] @ w0 + h @ w + b).split(n, dim=2)
        s = torch.sigmoid(f) * s + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(s)
    return h @ v + c


def start(sizes, members, seed, output_bias=0., gates=1, scale=1., forget=1.):
    """Initial weights: gates = 1 for the simple recurrent network, 4 for the LSTM (bias of the forget gate 1)."""
    p, n, q = sizes
    g = torch.Generator().manual_seed(seed)
    b = torch.zeros(members, 1, gates * n)
    if gates == 4:
        b[:, :, :n] = forget
    par = [torch.randn(members, p, gates * n, generator=g) / p ** .5, scale * torch.randn(members, n, gates * n, generator=g) / n ** .5, b,
           torch.randn(members, n, q, generator=g) * .1 / n ** .5, torch.full((members, 1, q), float(output_bias))]
    return [v.requires_grad_() for v in par]


def start_lstm(sizes, members, seed, output_bias=0.):
    return start(sizes, members, seed, output_bias, 4)


def jacobians(scale=None, forget=None, L=60, R=20):
    """Median spectral norm of the derivative of the state at time t with respect to the state at time t - k."""
    rng, res = np.random.default_rng(2026), []
    for _ in range(R):
        J, norms = None, []
        if scale is not None:
            w, h = scale * rng.standard_normal((N, N)) / N ** .5, np.zeros(N)
            for t in range(L + 20):
                h = np.tanh(w @ h + .5 * rng.standard_normal(N))
                if t >= 20:
                    D = (1 - h ** 2)[:, None] * w
                    J = D if J is None else D @ J
                    norms.append(np.linalg.norm(J, 2))
        else:                                                       # memory cell: product of the forget gates
            c = np.ones(N)
            for t in range(L):
                c = c / (1 + np.exp(-(forget + .5 * rng.standard_normal(N))))
                norms.append(c.max())
        res.append(norms)
    return np.median(res, axis=0)


def memory(a):
    kind, k = a
    gates, scale, forget = CASES[kind]
    net = recurrent if gates == 1 else lstm
    par, g = start((1, 16, 1), 8, 2026, 0., gates, scale, forget), torch.Generator().manual_seed(k)
    opt = torch.optim.Adam(par, lr=.01)

    def batch(B):
        x = .5 * torch.randn(8, B, k + 1, 1, generator=g)
        y = (torch.rand(8, B, generator=g) < .5) * 1.
        x[:, :, 0, 0] = 2 * y - 1
        return x, y
    for _ in range(500):
        x, y = batch(64)
        opt.zero_grad()
        torch.nn.functional.binary_cross_entropy_with_logits(net(par, x)[..., 0], y, reduction="none").mean(dim=1).sum().backward()
        size = sum((v.grad ** 2).flatten(1).sum(dim=1) for v in par).sqrt()
        for v in par:
            v.grad *= torch.clamp(1 / (size + 1e-12), max=1.)[:, None, None]
        opt.step()
    with torch.no_grad():
        x, y = batch(2000)
        return kind, k, ((net(par, x)[..., 0] > 0) == (y > .5)).double().mean(dim=1).numpy()


def main():
    from concurrent.futures import ProcessPoolExecutor
    plt = pyplot()
    curves = {"RNN, scale 0.7": jacobians(scale=.7), "RNN, scale 1.1": jacobians(scale=1.1), "RNN, scale 2": jacobians(scale=2.), "LSTM, forget bias 1": jacobians(forget=1.), "LSTM, forget bias 5": jacobians(forget=5.)}
    with ProcessPoolExecutor(max_workers=8) as pool:
        acc = {(a, k): r for a, k, r in pool.map(memory, [(a, k) for k in reversed(LAGS) for a in CASES])}
    fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.7), layout="constrained")
    for (n, v), c, s in zip(curves.items(), (BLUE, BLUE, BLUE, RED, RED), (":", "--", "-", ":", "-")):
        ax[0].semilogy(range(1, len(v) + 1), v, s, color=c, lw=1.3, label=n)
    ax[0].set(xlabel="lag $k$", ylabel="norm of the derivative", ylim=(1e-9, 1e18))
    ax[0].legend(frameon=False, fontsize=6.5, loc="upper left")
    for n, c, s in zip(CASES, (BLUE, BLUE, RED, RED), ("o:", "o--", "s:", "s-")):
        ax[1].plot(LAGS, [acc[n, k].mean() for k in LAGS], s, color=c, ms=4, label=n)
    ax[1].axhline(.5, color=GREY, lw=.7, ls=":")
    ax[1].set(xlabel="lag $k$ of the signal", ylabel="correct classifications", ylim=(.4, 1.03))
    ax[1].legend(frameon=False, fontsize=6.5)
    save(fig, OUTPUT / "SFEvanishing")
    write(OUTPUT / "SFEvanishing.csv", ["case", "lag", "value"], [(n, k, float(v[k - 1])) for n, v in curves.items() for k in (1, 10, 20, 40, 60)] + [("accuracy " + n, k, float(v.mean())) for (n, k), v in sorted(acc.items())])
    return {**{n: float(v[-1]) for n, v in curves.items()}, **{f"accuracy {n}, {k}": float(v.mean()) for (n, k), v in acc.items()}}


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
