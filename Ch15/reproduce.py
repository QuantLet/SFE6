"""Regenerate the figures, table bodies and numbers of Chapter 15 and check the properties that the text states.

Author: Daniel Traian Pele
"""
import pickle
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "tables"
NAMES = ["SFEbtcCalls", "SFElpCompare", "SFEgarchOptions", "SFEgarchM", "SFEbtcHourly", "SFEvolfunction", "SFEdaxReturnDistribution", "SFENewsImpactCurve"]
METHODS = ("BS-implied", "BS-hist", "GARCH", "TGARCH")


def run(name):
    """Run a Quantlet in its own process and return the result of its main()."""
    code = ("import sys, pickle\n"
            "if __name__ == '__main__':\n"
            "    sys.path.insert(0, sys.argv[1])\n"
            f"    import {name}\n"
            f"    sys.stdout.buffer.write(pickle.dumps({name}.main()))\n")
    r = subprocess.run([sys.executable, "-B", "-c", code, str(ROOT / name)], capture_output=True)
    if r.returncode:
        raise RuntimeError(f"{name}: {r.stderr.decode()[-2000:]}")
    return pickle.loads(r.stdout)


def number(value, digits=2):
    s = f"{round(value, digits) + 0.:,.{digits}f}".replace(",", r"\,")
    return s.replace("-", "$-$") if s.startswith("-") else s


def write(name, rows):
    (TABLES / f"{name}.tex").write_text("\n".join(rows) + "\n")


def main():
    TABLES.mkdir(exist_ok=True)
    with ThreadPoolExecutor(2) as pool:
        r = dict(zip(NAMES, pool.map(run, NAMES)))
    bc, lp, go, gm, ho, vf, dd, ni = (r[k] for k in NAMES)

    # ---- properties that the text states
    for x, q in lp.items():
        assert abs(q["bias_direct"] - q["theory_direct"]) < .006 and abs(q["bias_residual"] - q["theory_residual"]) < .002
        assert q["rmse_residual"] < q["rmse_direct"] and abs(q["sd_residual"] / q["theory_sd"] - 1) < .08
    assert lp[0.]["rmse_direct"] > 6 * lp[0.]["rmse_residual"]
    for k in vf:
        q = vf[k]
        assert min(q["left"] - 1.96 * q["se"][0], q["right"] - 1.96 * q["se"][2]) > q["centre"] + 1.96 * q["se"][1]
        assert abs(q["left"] - q["right"]) < 1.96 * np.hypot(q["se"][0], q["se"][2])
        assert q["max_direct_difference"] < .01
    assert ni["DAX"]["1sd"][2] > 2.5 and ni["DAX"]["2sd"][2] > 2.5 and abs(ni["BTC"]["1sd"][2]) < 1 and 1.645 < ni["BTC"]["2sd"][2] < 1.96
    assert dd["beyond3"] > 5 * dd["beyond3_normal"] and dd["peak"] > dd["peak_normal"]
    for g in ("symmetric", "leverage", "inverse"):
        assert abs(go[g]["cov"] - go[g]["cov_theory"]) < .0015 and abs(go[g]["sd90"] / go[g]["sd90_theory"] - 1) < .002
    assert go["leverage"]["sdQ"] > go["symmetric"]["sdQ"] > .012 > go["inverse"]["sdQ"]
    assert all(go["bound", x] > 0 for x in (.05, .1, .5))
    dev = {(g, t, m): 100 * (go[g][t, m][0] / go["BS", t, m] - 1) for g in ("symmetric", "leverage", "inverse") for t in (30, 90) for m in (.9, .95, 1., 1.05, 1.1)}
    err = {k: 100 * go[k[0]][k[1], k[2]][1] / go["BS", k[1], k[2]] for k in dev}
    assert dev["leverage", 30, 1.1] < -30 and dev["inverse", 30, 1.1] > 30
    lr = {n: 2 * (gm[n, "TGARCH"]["loglik"] - gm[n, "GARCH"]["loglik"]) for n in ("DAX", "BTC")}
    assert lr["DAX"] > 50 and 3.84 < lr["BTC"] < 6.63
    p, e = gm["DAX", "TGARCH"]["par"], gm["DAX", "TGARCH"]["se"]
    assert p[2] < 1.96 * e[2] and p[1] > 4 * e[1] and p[4] > 1.96 * e[4]
    assert all(gm["BTC", m]["par"][4] < 1.96 * gm["BTC", m]["se"][4] for m in ("GARCH", "TGARCH"))
    al, fu = bc["cells"]["all"], bc["full"]["cells"]["all"]
    for g, q in bc["cells"].items():
        assert q["BS-implied"] == min(q[m] for m in METHODS)
        if g == "all" or g[1][1] > .95:
            assert q["TGARCH"] < q["GARCH"] and q["BS-hist"] < q["TGARCH"]
    assert bc["t", "TGARCH", "GARCH"] < -2.5 and bc["t", "TGARCH", "BS-implied"] > 2.5 and bc["t", "TGARCH", "BS-hist"] > 1.96 and fu["TGARCH"] > 4 * al["TGARCH"]
    assert al["bias GARCH"] > .3 and al["bias TGARCH"] > .3

    # ---- tables
    write("lp", [f"{number(x, 1)} & {number(q['v'], 3)} & " + " & ".join(f"{q[k]:.3f}" for k in ("bias_direct", "theory_direct", "rmse_direct", "bias_residual", "theory_residual", "rmse_residual")) + r" \\" for x, q in lp.items()])
    write("options", [f"{t} & {m:.2f} & {100 * go['BS', t, m]:.3f} & " + " & ".join(f"{number(dev[g, t, m], 1)} & ({err[g, t, m]:.1f})" for g in ("symmetric", "leverage", "inverse")) + r" \\" + (r"\hline" if (t, m) == (30, 1.1) else "") for t in (30, 90) for m in (.9, .95, 1., 1.05, 1.1)])
    old = {"omega": ("0.166", "0.191"), "alpha": ("0.144", ""), "alpha_1": ("", "0.201"), "alpha_2": ("", "0.045"), "beta": ("0.776", "0.774"), "lambda": ("0.069", "0.039")}
    olds = {"omega": ("0.010", "0.014"), "alpha": ("0.006", ""), "alpha_1": ("", "0.008"), "alpha_2": ("", "0.011"), "beta": ("0.012", "0.016"), "lambda": ("0.018", "0.018")}
    idx = {"omega": 0, "alpha": 1, "alpha_1": 1, "alpha_2": 2, "beta": 3, "lambda": 4}
    rows = []
    for k, i in idx.items():
        a, b = [r"$\%s$" % k], [""]
        for m, u, v in zip(("GARCH", "TGARCH"), old[k], olds[k]):
            a.append(u)
            b.append(f"({v})" if v else "")
        for n in ("DAX", "BTC"):
            for m in ("GARCH", "TGARCH"):
                show = k not in (("alpha_1", "alpha_2") if m == "GARCH" else ("alpha",))
                a.append(f"{gm[n, m]['par'][i]:.3f}" if show else "")
                b.append(f"({gm[n, m]['se'][i]:.3f})" if show else "")
        rows += [" & ".join(a) + r" \\", " & ".join(b) + r" \\"]
    rows[-1] += r"\hline"
    rows.append(r"$-2\log L$ & $-$7\,698 & $-$7\,719 & " + " & ".join(number(-2 * gm[n, m]["loglik"], 1) for n in ("DAX", "BTC") for m in ("GARCH", "TGARCH")) + r" \\")
    write("garchm", rows)
    rows, names = [], {(.8, .95): "$0.80-0.95$", (.95, 1.05): "$0.95-1.05$", (1.05, 1.25): "$1.05-1.25$"}
    for g, q in bc["cells"].items():
        a = "all & " if g == "all" else (f"{g[0][0]}--{g[0][1]} & " if g[1][0] == .8 else " & ") + names[g[1]]
        rows.append(a + f" & {number(q['n'], 0)} & " + " & ".join(f"{q[m]:.3f}" for m in METHODS) + " & " + " & ".join(number(100 * q["bias " + m], 0) for m in METHODS) + r" \\" + (r"\hline" if g != "all" and g[1][1] == 1.25 else ""))
    write("calls", rows)

    # ---- values in the text
    b, x = vf["BTC"], vf["EURUSD"]
    iv = {(k, i): float(np.nanmedian(bc["iv"][k][(np.abs(bc["M"] - 1) < .05) & (bc["tau"] >= lo) & (bc["tau"] < hi)])) for k in ("market", "GARCH", "TGARCH", "BS-hist") for i, (lo, hi) in enumerate(((7, 30), (30, 90)))}
    year = {m: gm["BTC", m]["sd_Q"] * np.sqrt(365) for m in ("GARCH", "TGARCH")}
    f = bc["full"]["par"]["GARCH"]
    v = {"HourN": number(ho["n"], 0), "HourSd": number(ho["sd"]), "HourKurt": number(ho["kurt"], 0), "HourMin": number(ho["min"], 1), "HourMax": number(ho["max"], 1),
         "VolLeft": number(b["left"]), "VolCentre": number(b["centre"]), "VolRight": number(b["right"]), "VolX": number(b["x"], 1), "VolRtwo": number(100 * b["r2"], 1), "VolH": number(b["h"], 1),
         "FxN": number(x["n"], 0), "FxLeft": number(x["left"]), "FxCentre": number(x["centre"]), "FxRight": number(x["right"]), "FxX": number(x["x"], 1), "FxRtwo": number(100 * x["r2"], 1), "FxH": number(x["h"], 1),
         "DaxN": number(dd["n"], 0), "DaxH": number(dd["h"]), "DaxBeyond": number(dd["beyond3"], 0), "DaxBeyondNormal": number(dd["beyond3_normal"], 0), "DaxKurt": number(dd["kurt"], 0),
         "NicLeft": number(ni["DAX"]["2sd"][0], 1), "NicRight": number(ni["DAX"]["2sd"][1], 1), "NicT": number(ni["DAX"]["2sd"][2], 1), "NicX": number(2 * ni["DAX"]["sd"], 1), "NicBtcT": number(ni["BTC"]["2sd"][2], 1),
         "BoundSmall": number(go["bound", .05]), "BoundHalf": number(go["bound", .5]),
         "SdQsym": number(100 * go["symmetric"]["sdQ"], 3), "SdQlev": number(100 * go["leverage"]["sdQ"], 3), "SdQinv": number(100 * go["inverse"]["sdQ"], 3),
         "OptLev": number(-dev["leverage", 30, 1.1], 0), "OptInv": number(dev["inverse", 30, 1.1], 0), "OptAtm": number(-dev["symmetric", 30, 1.], 1),
         "LrDax": number(lr["DAX"], 1), "LrBtc": number(lr["BTC"], 1), "PersDax": number(gm["DAX", "GARCH"]["persistence"]), "PersBtc": number(gm["BTC", "GARCH"]["persistence"]), "PersFull": number((f[1] + f[2]) / 2 + f[3]),
         "BtcBetaSe": number(gm["BTC", "GARCH"]["se"][3]), "CallsN": number(bc["n"], 0), "CallsDays": number(bc["days"], 0),
         "UImplied": number(al["BS-implied"]), "UHist": number(al["BS-hist"]), "UGarch": number(al["GARCH"]), "UTgarch": number(al["TGARCH"]), "UGarchFull": number(fu["GARCH"]), "UTgarchFull": number(fu["TGARCH"]),
         "TTgarchGarch": number(bc["t", "TGARCH", "GARCH"], 1), "TTgarchHist": number(bc["t", "TGARCH", "BS-hist"], 1), "TTgarchImplied": number(bc["t", "TGARCH", "BS-implied"], 1),
         "IvMarket": number(100 * iv["market", 1], 0), "IvGarch": number(100 * iv["GARCH", 1], 0), "IvHist": number(100 * iv["BS-hist", 1], 0), "LongRun": number(year["GARCH"], 0),
         "LongRunFull": number(np.sqrt(365 * f[0] / (1 - (f[1] + f[2]) / 2 - f[3])), 0), "BiasGarch": number(100 * al["bias GARCH"], 0), "BiasTgarch": number(100 * al["bias TGARCH"], 0)}
    lines = ["% Generated by QuantLets/Ch15/reproduce.py. Do not edit by hand."] + [f"\\newcommand{{\\ChFifteen{k}}}{{{x}}}" for k, x in v.items()]
    (ROOT / "chapter_values.tex").write_text("\n".join(lines) + "\n")
    return v


if __name__ == "__main__":
    for k, x in main().items():
        print(f"ChFifteen{k} = {x}")
