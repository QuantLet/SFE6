"""Bivariate GARCH models for DAX and FTSE 100 returns: BEKK, CCC and DCC (Section 13.4.5, Table 13.8, Figures 13.11, 13.12).

Daily log returns in percent on common trading days, December 2016 - November 2026 (EODHD; FTSE 100 represented by the iShares
ETF), centred. BEKK: H_t = C0 C0' + A' e e' A + B' H_(t-1) B with C0 lower triangular (11 parameters), Gaussian QML from several
starting values, sandwich standard errors with numerical derivatives. CCC and DCC: univariate GARCH(1,1) in the first step; DCC with
correlation targeting, Omega = (1 - gamma - delta) R, in the second step. All models start at the sample covariance matrix.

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
LABELS = ("c11", "c21", "c22", "a11", "a21", "a12", "a22", "b11", "b21", "b12", "b22")


def load():
    raw = {}
    with (OUTPUT / "observations.csv").open() as f:
        for r in csv.DictReader(f):
            raw.setdefault(r["series"], {})[r["date"]] = float(r["value"])
    days = sorted(raw["DAX"].keys() & raw["FTSE 100"].keys())
    r = 100 * np.diff(np.log([[raw["DAX"][d], raw["FTSE 100"][d]] for d in days]), axis=0)
    return np.array(days[1:], dtype="datetime64[D]"), r - r.mean(axis=0)


def matrices(q):
    return np.array([[q[0], 0.], [q[1], q[2]]]), np.array([[q[3], q[5]], [q[4], q[6]]]), np.array([[q[7], q[9]], [q[8], q[10]]])


def bekk_path(q, e, H0):
    """H_1, ..., H_n. With B' = P D P^(-1) the recursion for P^(-1) H P^(-T) is a set of scalar filters."""
    C, A, B = matrices(q)
    d, P = np.linalg.eig(B.T.astype(complex))
    Pi = np.linalg.inv(P)
    x = (e[:-1] @ A) @ Pi.T
    u = np.einsum("ti,tj->tij", x, x) + Pi @ (C @ C.T) @ Pi.T
    g0 = Pi @ H0 @ Pi.T
    G = np.empty((len(e), 2, 2), complex)
    G[0] = g0
    for i in range(2):
        for j in range(2):
            c = d[i] * d[j]
            G[1:, i, j] = lfilter([1.], [1., -c], u[:, i, j], zi=[c * g0[i, j]])[0]
    return np.einsum("ij,tjk,lk->til", P, G, P).real


def terms(e, H):
    det = H[:, 0, 0] * H[:, 1, 1] - H[:, 0, 1] ** 2
    if not np.all(det > 0):
        return np.full(len(e), -1e6)
    quad = (H[:, 1, 1] * e[:, 0] ** 2 - 2 * H[:, 0, 1] * e[:, 0] * e[:, 1] + H[:, 0, 0] * e[:, 1] ** 2) / det
    return -np.log(2 * np.pi) - .5 * np.log(det) - .5 * quad


def objective(q, e, H0):
    _, A, B = matrices(q)
    if max(abs(np.linalg.eigvals(np.kron(A, A) + np.kron(B, B)))) > .99999:
        return 1e3
    return -terms(e, bekk_path(q, e, H0)).mean()


def solve(task):
    q, e, H0 = task
    for _ in range(4):
        r = minimize(objective, q, args=(e, H0), method="Nelder-Mead", options={"maxiter": 4000, "maxfev": 4000, "xatol": 1e-6, "fatol": 1e-10, "adaptive": True})
        s = minimize(objective, r.x, args=(e, H0), method="BFGS", options={"gtol": 1e-6})
        better, q = (s if s.fun < r.fun else r), (s.x if s.fun < r.fun else r.x)
    return float(better.fun), q


def starts(H0):
    out = []
    for a, b, off in ((.3, .94, 0.), (.4, .88, .05), (.35, .9, -.05), (.25, .95, .02)):
        A, B = np.array([[a, off], [off, a]]), np.diag([b, b])
        S = H0 - A.T @ H0 @ A - B.T @ H0 @ B
        w, V = np.linalg.eigh((S + S.T) / 2)
        C = np.linalg.cholesky(V @ np.diag(np.maximum(w, .002)) @ V.T)
        out.append(np.array([C[0, 0], C[1, 0], C[1, 1], a, off, off, a, b, 0., 0., b]))
    return out


def normalise(q):
    """Signs: c11, c22, a11, b11 > 0."""
    q = q.copy()
    for s, i in ((slice(0, 2), 0), (slice(2, 3), 2), (slice(3, 7), 3), (slice(7, 11), 7)):
        if q[i] < 0:
            q[s] *= -1
    return q


def sandwich(q, e, H0):
    f = lambda v: terms(e, bekk_path(v, e, H0))
    k, n = len(q), len(e)
    h = 1e-4 * np.maximum(abs(q), .05)
    E = np.diag(h)
    score = np.column_stack([(f(q + E[i]) - f(q - E[i])) / (2 * h[i]) for i in range(k)])
    g = lambda v: f(v).sum()
    J = np.empty((k, k))
    for i in range(k):
        for j in range(i, k):
            J[i, j] = J[j, i] = -(g(q + E[i] + E[j]) - g(q + E[i] - E[j]) - g(q - E[i] + E[j]) + g(q - E[i] - E[j])) / (4 * h[i] * h[j])
    Ji = np.linalg.inv(J)
    return np.sqrt(np.diag(Ji @ (score.T @ score) @ Ji))


def garch(x):
    v = np.mean(x ** 2)
    path = lambda p: np.r_[v, lfilter([1.], [1., -p[2]], p[0] + p[1] * x[:-1] ** 2, zi=[p[2] * v])[0]]

    def f(p):
        if min(p) < 0 or p[1] + p[2] >= 1:
            return 1e3
        s = path(p)
        return .5 * np.mean(np.log(s) + x ** 2 / s)
    r = minimize(f, [.05 * v, .1, .85], method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-11, "maxiter": 4000})
    return r.x, path(r.x)


def correlation_path(q, v, R):
    g, d = q
    Q = np.empty((len(v), 3))
    for k, (i, j) in enumerate(((0, 0), (0, 1), (1, 1))):
        u = (1 - g - d) * R[i, j] + g * v[:-1, i] * v[:-1, j]
        Q[:, k] = np.r_[R[i, j], lfilter([1.], [1., -d], u, zi=[d * R[i, j]])[0]]
    return Q[:, 1] / np.sqrt(Q[:, 0] * Q[:, 2])


def assemble(h, rho):
    c = rho * np.sqrt(h[:, 0] * h[:, 1])
    return np.stack([np.stack([h[:, 0], c], 1), np.stack([c, h[:, 1]], 1)], 1)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    d, e = load()
    n, H0 = len(e), e.T @ e / len(e)
    with ProcessPoolExecutor(max_workers=4) as pool:
        fits = list(pool.map(solve, [(q, e, H0) for q in starts(H0)]))
    best = min(fits, key=lambda r: r[0])
    q = normalise(best[1])
    se, H = sandwich(q, e, H0), bekk_path(q, e, H0)
    ll = {"BEKK": float(terms(e, H).sum())}
    uni = [garch(e[:, j]) for j in range(2)]
    h = np.column_stack([u[1] for u in uni])
    v = e / np.sqrt(h)
    R = np.corrcoef(v.T)
    ll["CCC"] = float(terms(e, assemble(h, np.full(n, R[0, 1]))).sum())

    def f(p):
        return 1e3 if min(p) < 0 or sum(p) >= 1 else -terms(e, assemble(h, correlation_path(p, v, R))).mean()
    r = min((minimize(f, s, method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-11}) for s in ([.03, .94], [.05, .8], [.02, .5])), key=lambda r: r.fun)
    rho = correlation_path(r.x, v, R)
    ll["DCC"] = -float(r.fun) * n
    k = {"BEKK": 11, "CCC": 7, "DCC": 9}  # CCC: 2 x 3 + 1; DCC: 2 x 3 + 1 + 2
    bic = {m: -2 * ll[m] + k[m] * np.log(n) for m in ll}
    _, A, B = matrices(q)
    rho_b = H[:, 0, 1] / np.sqrt(H[:, 0, 0] * H[:, 1, 1])
    with (OUTPUT / "SFEmvol02.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["date", "h11_bekk", "h12_bekk", "h22_bekk", "rho_bekk", "rho_dcc"])
        w.writerows([str(a), *(round(float(x), 6) for x in b)] for a, b in zip(d, np.column_stack([H[:, 0, 0], H[:, 0, 1], H[:, 1, 1], rho_b, rho])))
    with (OUTPUT / "SFEmvol02_parameters.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "parameter", "estimate", "robust_se"])
        w.writerows(["BEKK", a, round(float(b), 6), round(float(c), 6)] for a, b, c in zip(LABELS, q, se))
        w.writerows(["CCC/DCC", f"{p}_{s}", round(float(x), 6), ""] for s, u in zip(("DAX", "FTSE"), uni) for p, x in zip(("omega", "alpha", "beta"), u[0]))
        w.writerows([["CCC", "rho", round(float(R[0, 1]), 6), ""], ["DCC", "gamma", round(float(r.x[0]), 6), ""], ["DCC", "delta", round(float(r.x[1]), 6), ""]])

    fig, axes = plt.subplots(3, 1, figsize=(5.5, 4.6), sharex=True, layout="constrained")
    for ax, x, title in zip(axes, (H[:, 0, 0], H[:, 0, 1], H[:, 1, 1]), ("Variance, DAX", "Covariance", "Variance, FTSE 100")):
        ax.spines[["top", "right"]].set_visible(False)
        ax.plot(d, x, color="#0057D9", lw=.8)
        ax.set_title(title, fontsize=9)
        ax.set(xlim=(d[0], d[-1]), ylim=(min(0, 1.05 * x.min()), None))
    fig.savefig(OUTPUT / "SFEmvol02.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEmvol02.png", dpi=180, transparent=True)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.5, 2.5), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    ax.plot(d, rho_b, color="#0057D9", lw=.5, alpha=.55, label="BEKK")
    ax.plot(d, rho, color="#E84A00", lw=1.1, label="DCC")
    ax.axhline(R[0, 1], color="black", lw=.9, ls="--", label="CCC")
    ax.set(ylabel="Correlation", xlim=(d[0], d[-1]), ylim=(0, 1))
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower left")
    fig.savefig(OUTPUT / "SFEmvol02_correlation.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEmvol02_correlation.png", dpi=180, transparent=True)
    plt.close(fig)
    return {"n": n, "q": q, "se": se, "fits": [round(x[0] * n, 4) for x in fits], "ll": ll, "bic": bic, "persistence": float(max(abs(np.linalg.eigvals(np.kron(A, A) + np.kron(B, B))))),
            "uni": [u[0] for u in uni], "ccc": float(R[0, 1]), "dcc": r.x, "rho_dcc": (float(rho.min()), str(d[rho.argmin()]), float(rho.max()), str(d[rho.argmax()])),
            "rho_bekk": (float(rho_b.min()), str(d[rho_b.argmin()]), float(rho_b.max())), "cov_negative": float(np.mean(H[:, 0, 1] < 0)), "mindet": float(np.linalg.det(H).min()),
            "peak": (str(d[H[:, 0, 0].argmax()]), float(H[:, 0, 0].max()))}


if __name__ == "__main__":
    for a, b in main().items():
        print(a, b)
