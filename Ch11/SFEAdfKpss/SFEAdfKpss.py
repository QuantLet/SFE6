"""ADF and KPSS tests for log index values and log stock prices (Tables 11.5 and 11.6).

Data: the DAX, the FTSE 100 (iShares Core FTSE 100 ETF) and 20 large German and 20 large British stocks,
daily adjusted closes from 1 December 2016 to 30 November 2026 (EODHD). The ADF regression
Delta X_t = c [+ mu t] + (alpha-1) X_{t-1} + sum_{i=1}^p alpha_i Delta X_{t-i} + e_t is run with p = 0 and
p = 4, without and with a linear trend, always with a constant; 5% critical values from MacKinnon (1996).
The KPSS statistic uses the Bartlett lag windows T = int{4(n/100)^{1/4}} and T = int{12(n/100)^{1/4}}
(Kwiatkowski et al., 1992), without trend (level stationarity) and with trend; 5% critical values 0.463 and 0.146.

Author: Daniel Traian Pele
"""
import csv
import warnings
from pathlib import Path

import numpy as np
from statsmodels.tsa.stattools import adfuller, kpss

OUTPUT = Path(__file__).resolve().parent
KPSS_CRIT = {"c": .463, "ct": .146}


def load():
    with (OUTPUT / "observations.csv").open() as f:
        rows = list(csv.reader(f))
    return rows[0][1:], {name: np.log([float(r[j]) for r in rows[1:] if r[j] != ""])
                         for j, name in enumerate(rows[0][1:], start=1)}


def tests(x):
    n = len(x)
    lags = (int(4 * (n / 100) ** .25), int(12 * (n / 100) ** .25))
    out = {"n": n, "lags": lags}
    for reg in ("c", "ct"):
        for p in (0, 4):
            stat, _, _, _, crit = adfuller(x, maxlag=p, autolag=None, regression=reg)[:5]
            out[f"adf_{reg}_{p}"] = (stat, stat < crit["5%"], crit["5%"])
        for lag in lags:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")      # statsmodels warns when the statistic is beyond its p-value table
                stat = kpss(x, regression=reg, nlags=lag)[0]
            out[f"kpss_{reg}_{lag}"] = (stat, stat > KPSS_CRIT[reg], KPSS_CRIT[reg])
    return out


def main():
    names, series = load()
    res = {name: tests(series[name]) for name in names}
    keys = [k for k in res[names[0]] if k.startswith(("adf", "kpss"))]
    with (OUTPUT / "SFEAdfKpss.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series", "n"] + keys + [k + "_reject5" for k in keys])
        for name in names:
            r = res[name]
            w.writerow([name, r["n"]] + [round(r[k][0], 4) for k in keys] + [int(r[k][1]) for k in keys])
    return {"names": names, "res": res}


if __name__ == "__main__":
    out = main()
    for name in out["names"]:
        r = out["res"][name]
        cells = [f"{v[0]:7.2f}{'*' if v[1] else ' '}" for k, v in r.items() if k.startswith(("adf", "kpss"))]
        print(f"{name:22s}", " ".join(cells))
    print("KPSS lags", out["res"]["DAX"]["lags"], "ADF 5% crit", out["res"]["DAX"]["adf_c_0"][2], out["res"]["DAX"]["adf_ct_0"][2])
