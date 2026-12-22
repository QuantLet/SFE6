"""Binomial tree for a European call when dividends are fixed amounts of money (Table 7.5, Figure 7.2).

S0 = 230, K = 210, tau = 0.5, sigma = 0.25, r = 0.04545, five steps; two dividends of D = 1.00 are paid at
t*_1 = 0.15 and t*_2 = 0.35. The tree is built for the random component S~_j = S_j - D_j, where D_j is the
present value at t_j of the dividends still to be paid (7.6); the option value V~_j^k belongs to the actual
price S~_j^k + D_j. The script also draws the scheme of the non-recombining tree that results when the
dividend is subtracted from the stock price tree itself (Figure 7.2).

Author: Daniel Traian Pele
"""
import csv
from math import exp, sqrt
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent
DIVIDENDS = ((.15, 1.), (.35, 1.))


def present_value(t, r, dividends=DIVIDENDS):
    return sum(D * exp(-r * (ts - t)) for ts, D in dividends if t <= ts + 1e-12)


def tree(S0=230., K=210., tau=.5, sigma=.25, r=.04545, n=5, call=True, dividends=DIVIDENDS):
    dt_ = tau / n
    u = exp(sigma * sqrt(dt_))
    p = .5 + .5 * (r - sigma ** 2 / 2) * sqrt(dt_) / sigma
    D = [present_value(j * dt_, r, dividends) for j in range(n + 1)]
    S0_tilde = S0 - D[0]
    tilde = [[S0_tilde * u ** (2 * k - j) for k in range(j + 1)] for j in range(n + 1)]
    actual = [[s + D[j] for s in tilde[j]] for j in range(n + 1)]
    sign = 1 if call else -1
    option = [None] * (n + 1)
    option[n] = [max(sign * (s - K), 0.) for s in tilde[n]]
    for j in range(n - 1, -1, -1):
        option[j] = [exp(-r * dt_) * (p * option[j + 1][k + 1] + (1 - p) * option[j + 1][k]) for k in range(j + 1)]
    return {"u": u, "p": p, "D": D, "S0_tilde": S0_tilde, "tilde": tilde, "actual": actual, "option": option,
            "n": n, "dt": dt_}


def layout(t):
    """Rows of the printed table: V~_j^k in the row of its level S~_0 u^m, the actual price below it."""
    n = t["n"]
    levels = [t["S0_tilde"] * t["u"] ** m for m in range(n, -n - 1, -1)]
    rows = [[f"{lv:.2f}"] + [""] * (n + 1) for lv in levels] + [[""] + [""] * (n + 1)]
    for j in range(n + 1):
        for k in range(j + 1):
            r = n - (2 * k - j)
            rows[r][j + 1] = f"{t['option'][j][k]:.3f}"
            rows[r + 1][j + 1] = f"({t['actual'][j][k]:.2f})"
    return rows


def scheme():
    """Stock price tree with a fixed dividend D paid between t_1 and t_2: it no longer recombines."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "mathtext.fontset": "cm"})
    fig, ax = plt.subplots(figsize=(5.5, 2.95), layout="constrained")
    ax.axis("off")
    ax.set(xlim=(-.35, 3.75), ylim=(-3.9, 3.6))
    x = [0, 1, 2, 3]
    nodes = {(0, 0): "$S_0$", (1, 1): "$uS_0$", (1, -1): "$S_0/u$",
             (2, 2): "$u^2S_0-D$", (2, 0): "$S_0-D$", (2, -2): "$S_0/u^2-D$"}
    third = {3.0: "$u^3S_0-Du$", 1.0: "$uS_0-D/u$", 0.6: "$uS_0-Du$", -0.6: "$S_0/u-D/u$",
             -1.0: "$S_0/u-Du$", -3.0: "$S_0/u^3-D/u$"}
    def link(x0, y0, x1, y1, color="black"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", lw=.8, color=color, shrinkA=0, shrinkB=0))

    # Half-widths of the labels in data units keep the arrows clear of the text.
    half = {0: .12, 1: .17, 2: .33}
    for (j, m), label in nodes.items():
        ax.text(x[j], m, label, ha="center", va="center", fontsize=10)
    for to in (1, -1):
        link(x[0] + half[0], 0, x[1] - half[1], to)
    for m in (1, -1):
        for to in (m + 1, m - 1):
            link(x[1] + half[1], m, x[2] - half[2], to)
    children = {2: (3.0, 1.0), 0: (0.6, -0.6), -2: (-1.0, -3.0)}
    for m, (hi, lo) in children.items():
        for to in (hi, lo):
            link(x[2] + half[2], m, x[3] - .04, to, "#0057D9")
    for m, label in third.items():
        ax.text(x[3], m, label, ha="left", va="center", fontsize=9.5, color="#0057D9")
    ax.annotate("", xy=(3.65, -3.7), xytext=(-.3, -3.7), arrowprops=dict(arrowstyle="-|>", lw=.8, color="black"))
    for j in x:
        ax.plot([j, j], [-3.78, -3.62], color="black", lw=.8)
        ax.text(j, -3.85, f"$t_{j}$", ha="center", va="top", fontsize=10)
    ax.axvspan(1.25, 1.75, ymin=.04, ymax=1, color="#E84A00", alpha=.12, lw=0)
    ax.text(1.5, 3.45, "dividend $D$ paid at $t^*$", ha="center", va="center", fontsize=8.5, color="#E84A00")
    fig.savefig(OUTPUT / "SFEbitreeFDivScheme.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEbitreeFDivScheme.png", dpi=180, transparent=True)
    plt.close(fig)


def main():
    t = tree()
    rows = layout(t)
    with (OUTPUT / "SFEbitreeFDiv.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["random_component"] + [f"t={j * t['dt']:.1f}" for j in range(t["n"] + 1)])
        writer.writerows(rows)
        writer.writerow(["D_j"] + [f"{d:.4f}" for d in t["D"]])
    scheme()
    return {"V0": t["option"][0][0], "S0_tilde": t["S0_tilde"], "D": t["D"], "rows": rows,
            "V32": t["option"][3][2], "S32_tilde": t["tilde"][3][2], "S32": t["actual"][3][2],
            "V54": t["option"][5][4], "S54": t["tilde"][5][4]}


if __name__ == "__main__":
    out = main()
    for key, value in out.items():
        if key != "rows":
            print(key, value)
