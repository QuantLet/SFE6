"""Parameters of the block maxima, POT and Hill models of the portfolio losses in moving windows of 1000 days (Section 18.4,
Figure 18.16).

Author: Daniel Traian Pele
"""
import sys
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEclose"))
from SFEclose import pyplot, save  # noqa: E402


def main():
    plt = pyplot()
    z = np.load(OUTPUT.parent / "SFEvarEVTbacktest" / "parameters.npz")
    day = z["day"].astype("datetime64[D]")
    fig, ax = plt.subplots(2, 1, figsize=(5.8, 4), sharex=True, layout="constrained")
    ax[0].plot(day, z["gev"][:, 0], color="#BA007C", ls="-.", lw=1, label="block maxima")
    ax[0].plot(day, z["pot"][:, 0], color="#0057D9", lw=1, label="POT")
    ax[0].plot(day, z["pot"][:, 2], color="#E84A00", ls="--", lw=1, label="Hill")
    ax[0].axhline(0, color="#7A7A7A", lw=.6)
    ax[0].set_ylabel(r"$\hat{\gamma}$")
    ax[0].legend(frameon=False, fontsize=8, ncols=3, loc="lower center", bbox_to_anchor=(.5, 1))
    ax[1].plot(day, z["gev"][:, 2], color="#BA007C", ls="-.", lw=1)
    ax[1].plot(day, z["pot"][:, 1], color="#0057D9", lw=1)
    ax[1].set_ylabel(r"$\hat{\sigma}$, $\hat{\beta}$")
    save(fig, OUTPUT / "SFEvarEVTparams")
    q = lambda v: (float(v.min()), float(v.max()))  # noqa: E731
    return {"gev": q(z["gev"][:, 0]), "pot": q(z["pot"][:, 0]), "hill": q(z["pot"][:, 2]), "zpot": q(z["zpot"][:, 0]), "beta": q(z["pot"][:, 1]), "zbeta": q(z["zpot"][:, 1]), "index": q(z["gev"][:, 3])}


if __name__ == "__main__":
    print(main())
