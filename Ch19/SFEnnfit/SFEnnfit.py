"""Least squares fit of networks with one hidden layer: bias and variance as functions of the number H of neurons (Section 19.3, Figure 19.10); data and network functions of all Quantlets of the chapter.

Model Z = f(X) + e, X uniform on [-1, 1], e ~ N(0, 0.25), T = 200. The least squares estimator is computed with the
Levenberg-Marquardt method from several starting values; 60 samples. MSE in the figure: median over the samples.

Author: Daniel Traian Pele
"""
import csv
import os
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import torch

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
OUTPUT = Path(__file__).resolve().parent
BLUE, RED, GREY, PURPLE = "#0057D9", "#E84A00", "#7A7A7A", "#BA007C"


# ---------------------------------------------------------------- data and figures
def series(*names, start="1900-01-01", field="value"):
    """Common dates and matrix of the values (or volumes) of the series."""
    out = {n: {} for n in names}
    with (OUTPUT / "observations.csv").open() as f:
        for r in csv.DictReader(f):
            if r["series"] in out and r["date"] >= start:
                out[r["series"]][r["date"]] = float(r[field] or "nan")
    days = sorted(set.intersection(*(set(v) for v in out.values())))
    return np.array(days, "datetime64[D]"), np.array([[out[n][d] for n in names] for d in days])


def pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def save(fig, file):
    import matplotlib.pyplot as plt
    fig.savefig(f"{file}.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(f"{file}.png", dpi=200, transparent=True, metadata={"Software": None})
    plt.close(fig)


def write(file, header, rows):
    with open(file, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows([[f"{v:.6g}" if isinstance(v, float) else v for v in r] for r in rows])


def diebold_mariano(loss, benchmark, lags=5):
    """t statistic of the mean loss difference with the Newey-West variance; negative values favour the first forecast."""
    d = np.asarray(loss) - np.asarray(benchmark)
    n, z = len(d), d - d.mean()
    v = z @ z + 2 * sum((1 - k / (lags + 1)) * (z[k:] @ z[:-k]) for k in range(1, lags + 1))
    return d.mean() / np.sqrt(v) * n


# ---------------------------------------------------------------- networks
def network(sizes, members, seed, output_bias=0.):
    """Weights of a number of independent networks: list of (W, b) with the shapes (members, in, out) and (members, 1, out)."""
    g = torch.Generator().manual_seed(seed)
    par = []
    for i, (p, q) in enumerate(zip(sizes[:-1], sizes[1:])):
        last = i == len(sizes) - 2
        par += [torch.randn(members, p, q, generator=g) * (.1 if last else 1.) / p ** .5, torch.full((members, 1, q), output_bias) if last else torch.zeros(members, 1, q)]
    return [v.requires_grad_() for v in par]


def forward(par, x):
    """Outputs (members, T, q) of the networks with tanh neurons."""
    for i in range(0, len(par), 2):
        x = x @ par[i] + par[i + 1]
        if i < len(par) - 2:
            x = torch.tanh(x)
    return x


def train(x, z, loss, sizes, members=10, seed=2026, steps=400, batch=256, rate=.005, decay=1e-3, valid=.2, patience=8, output_bias=0., model=(network, forward)):
    """Ensemble of networks: Adam with weight decay and early stopping on the last part (valid) of the sample.

    Returns a function that computes the outputs (members, T, q). The initial weights and the order of the data differ between members."""
    x, z = torch.as_tensor(x), torch.as_tensor(z)
    n = int(len(x) * (1 - valid))
    par = model[0](sizes, members, seed, output_bias)
    opt = torch.optim.AdamW(par, lr=rate, weight_decay=decay)
    g = torch.Generator().manual_seed(seed + 1)
    best, keep, wait = torch.full((members,), np.inf), [v.detach().clone() for v in par], 0
    for step in range(steps):                                       # one step = one pass through the training sample
        order = torch.argsort(torch.rand(members, n, generator=g), dim=1)
        for i in range(0, n - batch // 2, batch):
            j = order[:, i:i + batch]
            opt.zero_grad()
            loss(model[1](par, x[j]), z[j]).mean(dim=1).sum().backward()
            opt.step()
        with torch.no_grad():
            v = loss(model[1](par, x[n:].expand(members, *x[n:].shape)), z[n:].expand(members, *z[n:].shape)).mean(dim=1)
            better = v < best - 1e-6
            best = torch.where(better, v, best)
            for a, b in zip(keep, par):
                a[better] = b[better]
            wait = 0 if better.any() else wait + 1
        if wait >= patience:
            break
    def predict(u):
        with torch.no_grad():
            u = torch.as_tensor(u)
            return model[1](keep, u.expand(members, *u.shape)).numpy()
    return predict


def least_squares(x, z, H, starts=5, steps=150, seed=2026):
    """Levenberg-Marquardt method for R samples at once, x (R, T, p), z (R, T). Returns the output function with the best start."""
    R, T, p = x.shape
    one = np.ones((R, T, 1))
    X, rng, best = np.concatenate([one, x], axis=2), np.random.default_rng(seed), None
    out = lambda X, w, v: v[:, None, 0] + np.einsum("rth,rh->rt", np.tanh(X @ w), v[:, 1:])
    m = (p + 1) * H + H + 1
    for _ in range(starts):
        w = rng.standard_normal((R, p + 1, H)) * 3
        A = np.concatenate([one, np.tanh(X @ w)], axis=2)
        v = np.linalg.solve(A.transpose(0, 2, 1) @ A + 1e-3 * np.eye(H + 1), (A.transpose(0, 2, 1) @ z[..., None]))[..., 0]
        lam, sse = np.full(R, 1e-2), ((z - out(X, w, v)) ** 2).sum(axis=1)
        for _ in range(steps):
            a = np.tanh(X @ w)
            d = (1 - a * a) * v[:, None, 1:]
            J = np.concatenate([(X[..., None] * d[:, :, None, :]).reshape(R, T, -1), one, a], axis=2)
            e = z - v[:, None, 0] - np.einsum("rth,rh->rt", a, v[:, 1:])
            K = J.transpose(0, 2, 1) @ J
            s = np.linalg.solve(K + lam[:, None, None] * np.eye(m), J.transpose(0, 2, 1) @ e[..., None])[..., 0]
            w1, v1 = w + s[:, :(p + 1) * H].reshape(R, p + 1, H), v + s[:, (p + 1) * H:]
            new = ((z - out(X, w1, v1)) ** 2).sum(axis=1)
            ok = new < sse
            w, v, sse = np.where(ok[:, None, None], w1, w), np.where(ok[:, None], v1, v), np.where(ok, new, sse)
            lam = np.clip(np.where(ok, lam / 3, lam * 4), 1e-12, 1e12)
        if best is None:
            best = [w, v, sse]
        else:
            b = sse < best[2]
            best = [np.where(b[:, None, None], w, best[0]), np.where(b[:, None], v, best[1]), np.where(b, sse, best[2])]
    return (lambda u: out(np.concatenate([np.ones(u.shape[:2] + (1,)), u], axis=2), best[0], best[1])), best[2]


def target(x):
    return np.sin(3 * x) + .5 * np.cos(9 * x)


SIZES, GRID = (1, 2, 3, 4, 6, 8, 12, 16, 20), np.linspace(-1, 1, 201)


def sample(R=60, T=200, sigma=.5):
    rng = np.random.default_rng(2026)
    x = rng.uniform(-1, 1, (R, T, 1))
    return x, target(x[..., 0]) + sigma * rng.standard_normal((R, T))


def task(a):
    x, z = sample()
    fit, sse = least_squares(x, z, a[0], starts=2 if a[1] > 60 else 1, steps=a[1])
    return fit(np.broadcast_to(GRID[:, None], (len(x), 201, 1))), float(sse.mean() / x.shape[1])


def main():
    from concurrent.futures import ProcessPoolExecutor
    plt = pyplot()
    x, z = sample()
    f, rows, fits = target(GRID), [], {}
    jobs = [(H, s) for H in reversed(SIZES) for s in (1500, 60)]    # numerical search until convergence and stopped after 60 steps
    with ProcessPoolExecutor(max_workers=8) as pool:
        for (H, s), (m, rss) in sorted(zip(jobs, pool.map(task, jobs)), key=lambda r: r[0]):
            fits[H, s], ise = m, ((m - f) ** 2).mean(axis=1)
            rows.append((H, s, float(((m.mean(axis=0) - f) ** 2).mean()), float(m.var(axis=0).mean()), float(ise.mean()), float(np.median(ise)), float(ise.max()), rss))
    names = ("bias2", "var", "mse", "median", "max", "rss")
    write(OUTPUT / "SFEnnfit.csv", ["H", "steps", "squared_bias", "variance", "mse", "median_mse", "largest_mse", "mean_residual_sum_of_squares"], rows)
    fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.7), layout="constrained")
    ax[0].plot(x[0, :, 0], z[0], ".", color=GREY, ms=2)
    ax[0].plot(GRID, f, color="black", lw=1.2, label="$f$")
    for H, c, s in ((2, BLUE, "--"), (4, RED, "-"), (20, PURPLE, ":")):
        ax[0].plot(GRID, fits[H, 1500][0], s, color=c, lw=1.2, label=f"$H={H}$")
    ax[0].set(xlabel="$x$", ylim=(-3, 3))
    ax[0].legend(frameon=False, fontsize=8, ncols=2)
    a, b = (np.array([r for r in rows if r[1] == s]) for s in (60, 1500))
    ax[1].semilogy(a[:, 0], a[:, 2], "o--", ms=3, color=BLUE, label="squared bias, stopped")
    ax[1].semilogy(a[:, 0], a[:, 3], "s:", ms=3, color=PURPLE, label="variance, stopped")
    ax[1].semilogy(a[:, 0], a[:, 5], "v-.", ms=3, color=GREY, label="MSE, stopped")
    ax[1].semilogy(b[:, 0], b[:, 5], "^-", ms=3, color=RED, label="MSE, least squares")
    ax[1].set(xlabel="number $H$ of neurons", ylim=(1e-4, 20))
    ax[1].legend(frameon=False, fontsize=6.5, ncols=2, loc="upper center")
    save(fig, OUTPUT / "SFEnnfit")
    return {(r[0], r[1]): dict(zip(names, r[2:])) for r in rows}


if __name__ == "__main__":
    for k, v in main().items():
        print(k, {a: round(b, 4) for a, b in v.items()})
