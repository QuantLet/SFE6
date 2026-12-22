"""One step of the trinomial model (Figure 8.4).

From the price S_j^k at time t_j the price moves to u_1 S_j^k, u_2 S_j^k or u_3 S_j^k at time t_{j+1} with
the probabilities p_1, p_2 and p_3. With the recombination condition u_1 u_3 = u_2^2 these are the nodes
S_{j+1}^{k+1}, S_{j+1}^k and S_{j+1}^{k-1}. The script draws the scheme; it uses no data.

Author: Daniel Traian Pele
"""
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})

    fig, ax = plt.subplots(figsize=(4.2, 2.3), layout="constrained")
    ax.set_axis_off()
    start = (0., 0.)
    ends = [(1., 1.), (1., 0.), (1., -1.)]
    labels = [r"$u_1S_j^k=S_{j+1}^{k+1}$", r"$u_2S_j^k=S_{j+1}^{k}$", r"$u_3S_j^k=S_{j+1}^{k-1}$"]
    probs = [r"$p_1$", r"$p_2$", r"$p_3$"]
    ax.plot(*start, "o", color="#0057D9", ms=5)
    ax.text(-.04, 0, r"$S_j^k$", ha="right", va="center", fontsize=10)
    for (x, y), lab, pr in zip(ends, labels, probs):
        ax.annotate("", xy=(x - .02, y * .98), xytext=(.02, y * .02),
                    arrowprops=dict(arrowstyle="-|>", color="#0057D9", lw=1.1, shrinkA=0, shrinkB=0))
        ax.plot(x, y, "o", color="#0057D9", ms=5)
        ax.text(x + .05, y, lab, ha="left", va="center", fontsize=10)
        ax.text(.5, y / 2 + .09, pr, ha="center", va="bottom", fontsize=10, color="#E84A00")
    ax.text(0, -1.35, r"$t_j$", ha="center", fontsize=9, color="0.3")
    ax.text(1, -1.35, r"$t_{j+1}=t_j+\Delta t$", ha="center", fontsize=9, color="0.3")
    ax.set_xlim(-.3, 1.75)
    ax.set_ylim(-1.45, 1.2)
    fig.savefig(OUTPUT / "SFEtrinomScheme.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEtrinomScheme.png", dpi=180, transparent=True)
    plt.close(fig)
    return {}


if __name__ == "__main__":
    main()
