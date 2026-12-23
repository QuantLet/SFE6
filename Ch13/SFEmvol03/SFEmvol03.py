"""Simulated variances and covariance of a bivariate BEKK model and of two univariate GARCH(1,1) models (Section 13.4.5,
Figure 13.13).

Parameters: estimates of SFEmvol02 for DAX and FTSE 100 returns in percent. The two univariate processes are independent. Both
models are driven by the same standard normal vectors xi_t, n = 2500 after 500 days, epsilon_t = H_t^(1/2) xi_t with the symmetric
square root.

Author: Daniel Traian Pele
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUTPUT = Path(__file__).resolve().parent
N, BURN, SEED = 2500, 500, 2026
C0 = np.array([[.21142, 0.], [.28581, .09721]])
A = np.array([[.19363, .07917], [.25749, .35749]])
B = np.array([[1.00157, .02506], [-.15643, .80430]])
UNI = np.array([[.06578, .12690, .81841], [.05601, .15222, .77344]])  # omega, alpha, beta


def root(H):
    """Symmetric square root of a 2 x 2 matrix."""
    s = np.sqrt(H[0, 0] * H[1, 1] - H[0, 1] ** 2)
    return (H + s * np.eye(2)) / np.sqrt(H[0, 0] + H[1, 1] + 2 * s)


def main():
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    xi = np.random.default_rng(SEED).standard_normal((N + BURN, 2))
    K = np.kron(A.T, A.T) + np.kron(B.T, B.T)
    sigma = np.linalg.solve(np.eye(4) - K, (C0 @ C0.T).ravel()).reshape(2, 2)  # unconditional covariance matrix
    H, h = sigma.copy(), UNI[:, 0] / (1 - UNI[:, 1] - UNI[:, 2])
    big, small = np.empty((N + BURN, 3)), np.empty((N + BURN, 2))
    for t in range(N + BURN):
        big[t], small[t] = (H[0, 0], H[0, 1], H[1, 1]), h
        e = root(H) @ xi[t]
        u = A.T @ e
        H = C0 @ C0.T + np.outer(u, u) + B.T @ H @ B
        h = UNI[:, 0] + UNI[:, 1] * h * xi[t] ** 2 + UNI[:, 2] * h
    big, small = big[BURN:], small[BURN:]
    t = np.arange(1, N + 1)
    np.savetxt(OUTPUT / "SFEmvol03.csv", np.column_stack([t, big, small]), delimiter=",", header="t,h11_bekk,h12_bekk,h22_bekk,h11_garch,h22_garch",
               comments="", fmt=["%d"] + 5 * ["%.6f"])
    fig, axes = plt.subplots(3, 1, figsize=(5.5, 4.6), sharex=True, layout="constrained")
    for ax, x, y, title in zip(axes, big.T, (small[:, 0], np.zeros(N), small[:, 1]), ("Variance, DAX parameters", "Covariance", "Variance, FTSE 100 parameters")):
        ax.spines[["top", "right"]].set_visible(False)
        ax.plot(t, x, color="#0057D9", lw=.8, label="BEKK")
        ax.plot(t, y, color="#E84A00", lw=.8, label="independent GARCH(1,1)")
        ax.set_title(title, fontsize=9)
        ax.set(xlim=(0, N), ylim=(min(0, x.min()), None))
    axes[0].legend(frameon=False, fontsize=8, ncol=2)
    axes[2].set_xlabel("$t$")
    fig.savefig(OUTPUT / "SFEmvol03.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEmvol03.png", dpi=180, transparent=True)
    plt.close(fig)
    rank = lambda x: np.argsort(np.argsort(x))
    return {"sigma": sigma, "corr_bekk": float(np.corrcoef(rank(big[:, 0]), rank(big[:, 2]))[0, 1]),
            "corr_uni": float(np.corrcoef(rank(small[:, 0]), rank(small[:, 1]))[0, 1]), "parameters": np.r_[C0[0, 0], C0[1], A.T.ravel(), B.T.ravel()], "uni": UNI}


if __name__ == "__main__":
    print(main())
