"""Covariance matrix of the first differences of the VDAX sub-indices and unit root tests (Section 20.2, Table 20.1).

Augmented Dickey-Fuller tests with a constant, number of lags chosen by the AIC; KPSS tests with the automatic bandwidth of statsmodels.

Author: Daniel Traian Pele
"""
import sys
import warnings
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEVolaPCA"))
from SFEVolaPCA import DAYS, MONTHS, vdax, vix, vstoxx, write  # noqa: E402


def main():
    from statsmodels.tsa.stattools import adfuller, kpss
    warnings.simplefilter("ignore")
    old, (_, x, _, _), (day, v30, sub) = vdax(), vix(), vstoxx()
    S = np.cov(np.diff(old / 100, axis=0), rowvar=False) * 1e5
    write(OUTPUT / "SFEVolaCov.csv", ["months", *map(str, MONTHS)], [(int(m), *map(float, s)) for m, s in zip(MONTHS, S)])
    rows, out = [], {"cov": S}
    for name, y, lab in (("VDAX", old, MONTHS), ("VIX", x, DAYS)):
        for j, m in enumerate(lab):
            a, b, d = adfuller(y[:, j]), kpss(y[:, j], nlags="auto"), adfuller(np.diff(y[:, j]))
            rows.append((name, int(m), float(a[0]), float(a[1]), float(b[0]), float(b[1]), float(d[0]), float(d[1])))
        q = np.array([r[2:] for r in rows if r[0] == name])
        out[name] = {"adf_p_min": q[:, 1].min(), "adf_p_max": q[:, 1].max(), "kpss_p_max": q[:, 3].max(), "diff_p_max": q[:, 5].max(), "diff_stat_max": q[:, 4].max()}
    write(OUTPUT / "SFEVolaCov_tests.csv", ["index", "maturity", "adf", "adf_p", "kpss", "kpss_p", "adf_diff", "adf_diff_p"], rows)
    ok = ~(np.isnan(sub[:, 0]) | np.isnan(v30))
    a, b = np.diff(v30[ok]), np.diff(sub[ok, 0])
    out["roll"] = {"constant": float(a.std()), "sub1": float(b.std()), "corr": float(np.corrcoef(a, b)[0, 1])}
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
