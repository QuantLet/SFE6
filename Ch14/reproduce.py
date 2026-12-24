"""Regenerate the figures, table bodies and numbers of Chapter 14 and check the properties that the text states.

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
NAMES = ["SFElmEstimators", "SFECondVola", "SFElmTests", "SFElmSpurious", "SFElmRV", "SFEfbmplots", "SFEfgnacf", "SFEarfima", "SFEcomplogreturns", "SFEfdescStat",
         "SFEresvarTest", "SFEgphTestResults"]
SERIES = ("FTSE 100", "BAYER", "SIEMENS", "VOLKSWAGEN")
MODELS = ("GARCH", "FIGARCH", "HYGARCH", "APARCH", "FIAPARCH")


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
    te, es, cv, sp, rv, ds, vs, gp = (r[k] for k in ("SFElmTests", "SFElmEstimators", "SFECondVola", "SFElmSpurious", "SFElmRV", "SFEfdescStat", "SFEresvarTest", "SFEgphTestResults"))

    # ---- properties that the text states
    assert abs(te["cv"]["vs"] - .1869) < 1e-4 and abs(te["cv"]["rs"] - 1.747) < 1e-3
    assert all(.035 < x < .07 for k in ("iid", "garch") for x in te[k]) and te["ar"][0] > .7 and max(te["ar"][1:]) < .07 and min(te["shift"]) > .99
    assert te["fi2"][3] > 2 * te["fi2"][2] and te["fi4"][3] > .99
    assert all(es[p, "GSP_%s" % b]["sd"] < es[p, "GPH_%s" % b]["sd"] for p in ("fi", "ar") for b in (.5, .65, .8))
    assert all(abs(es["fi", k]["bias"]) < .01 for k in ("GPH_0.5", "GSP_0.5", "GPH_0.8", "GSP_0.8", "EML")) and es["fi", "EML"]["rmse"] < es["fi", "GSP_0.8"]["rmse"]
    assert es["ar", "GSP_0.8"]["bias"] > .2 and es["ar", "EML"]["sd"] < 1e-6 and es["shift", "GSP_0.5"]["bias"] > .5
    crit = te["cv"]["vs"]
    for s in SERIES:
        assert max(vs["r", s]["vs", q] for q in (5, 10, 30, 60, 110)) < crit and vs["r", s]["lr", 80] > -1.645
        assert all(vs["abs", s]["lr", m] < -4 for m in (40, 80, 160)) and vs["abs", s]["vs", 5] > crit
        assert all(abs(gp["r", s, b][e]) < .15 for b in (.5, .6, .7, .8) for e in ("gph", "gsp"))
        assert all(gp["abs", s, b][e] > 3 * gp["abs", s, b]["se_" + e] for b in (.5, .6, .7, .8) for e in ("gph", "gsp"))
        L = {m: cv[s, m]["loglik"] for m in MODELS}
        assert L["GARCH"] < L["FIGARCH"] <= L["HYGARCH"] + 1e-3 and L["APARCH"] < L["FIAPARCH"] and L["FIGARCH"] < L["FIAPARCH"]
        assert L["APARCH"] - L["GARCH"] > L["FIGARCH"] - L["GARCH"]                    # asymmetry matters more than long memory
        assert 3 < cv[s, "FIAPARCH"]["par"]["nu"] < 6.5
    best = {s: min(MODELS, key=lambda m: cv[s, m]["bic"]) for s in SERIES}
    assert best == {"FTSE 100": "FIAPARCH", "BAYER": "APARCH", "SIEMENS": "FIAPARCH", "VOLKSWAGEN": "GARCH"}, best
    assert all(vs["abs", s]["vs", 110] < crit for s in SERIES[1:]) and vs["abs", "FTSE 100"]["vs", 110] > crit and vs["abs", "BAYER"]["vs", 30] < crit
    assert sp["BTC log RV"]["pW"] > .3 and min(sp["BTC log RV"][k] for k in ("pK", "pP")) > .3 and min(sp["simulated I(0.4)"][k] for k in ("pW", "pK", "pP")) > .3
    assert sp["simulated level shifts"]["pK"] < .05 and all(sp[s]["pW"] < .05 for s in ("FTSE 100", "SIEMENS", "VOLKSWAGEN")) and .05 < sp["BAYER"]["pW"] < .1
    assert rv["order"] == (0, 0) and rv[22, "ARFIMA"]["ratio"] < .95 and -1.96 < rv[22, "ARFIMA"]["dm"] < -1.5 and rv[22, "AR"]["dm"] > 2.5
    assert all(abs(rv[h, "ARFIMA"]["dm"]) < 1.96 for h in (1, 5)) and rv["weekday"][5] < rv["weekday"][6] < -.3 < min(rv["weekday"][:5])

    # ---- tables
    label = {"iid": "independent noise", "ar": r"AR(1), $\alpha=0.5$", "garch": "GARCH(1,1)", "fi2": "ARFIMA($0,0.2,0$)", "fi4": "ARFIMA($0,0.4,0$)", "shift": "level shift"}
    write("tests", [f"{t} & " + " & ".join(f"{100 * x:.1f}" for x in te[k]) + r" \\" + (r"\hline" if k in ("garch", "fi4") else "") for k, t in label.items()])
    rows = []
    for k, t in (("GPH_0.5", r"GPH, $m=[T^{0.5}]$"), ("GPH_0.65", r"GPH, $m=[T^{0.65}]$"), ("GPH_0.8", r"GPH, $m=[T^{0.8}]$"), ("GSP_0.5", r"GSP, $m=[T^{0.5}]$"), ("GSP_0.65", r"GSP, $m=[T^{0.65}]$"),
                 ("GSP_0.8", r"GSP, $m=[T^{0.8}]$"), ("EML", r"EML, ARFIMA($0,d,0$)")):
        rows.append(f"{t} & " + " & ".join(f"{number(es[p, k]['bias'], 3)} & {es[p, k]['rmse']:.3f}" for p in ("fi", "ar", "shift")) + r" \\" + (r"\hline" if k.endswith("0.8") else ""))
    write("estimators", rows)
    write("descriptive", [f"{t} & " + " & ".join(number(ds[s][k], d) for s in SERIES) + r" \\" for t, k, d in
                          (("Std. dev.", "sd", 2), ("Min", "min", 2), ("Max", "max", 2), ("Skewness", "skew", 2), ("Excess kurtosis", "kurt", 2), ("$Q^2(24)$", "q2", 1))])
    star = lambda x, c: number(x) + ("$^*$" if c else "")
    write("vs", [f"$V/S$, $q={q}$ & " + " & ".join(star(vs[f, s]["vs", q], vs[f, s]["vs", q] > crit) for f in ("abs", "sq") for s in SERIES) + r" \\" + (r"\hline" if q == 110 else "") for q in (5, 10, 30, 60, 110)]
          + [f"$t_{{LobRob}}$, $m={m}$ & " + " & ".join(star(vs[f, s]["lr", m], vs[f, s]["lr", m] < -1.645) for f in ("abs", "sq") for s in SERIES) + r" \\" for m in (40, 80, 160)])
    write("gph", [f"{t}, $[T^{{{b}}}]$ & " + " & ".join(number(gp[f, s, b][e]) for f in ("abs", "sq") for s in SERIES) + f" & {gp['abs', 'BAYER', b]['se_' + e]:.2f}" + r" \\" + (r"\hline" if (b, e) == (.8, "gph") else "")
                  for e, t in (("gph", "GPH"), ("gsp", "GSP")) for b in (.5, .6, .7, .8)])
    names = {"FTSE 100": "FTSE 100", "BAYER": "Bayer", "SIEMENS": "Siemens", "VOLKSWAGEN": "Volkswagen", "BTC log RV": r"Bitcoin, $\log RV_t$", "simulated I(0.4)": "simulated, $d=0.4$", "simulated level shifts": "simulated level shifts"}
    write("spurious", [f"{t} & {number(sp[s]['d'])} & " + " & ".join(number(x) for x in sp[s]["sub"]) + " & " + " & ".join(f"{sp[s][k]:.2f}" for k in ("pW", "pK", "pP")) + r" \\" + (r"\hline" if s in ("VOLKSWAGEN", "BTC log RV") else "") for s, t in names.items()])
    rows = []
    for m in MODELS:
        rows.append(f"$\\log L$, {m} & " + " & ".join(number(cv[s, m]["loglik"], 1) for s in SERIES) + r" \\" + (r"\hline" if m == "FIAPARCH" else ""))
    for m in MODELS:
        rows.append(f"BIC, {m} & " + " & ".join((r"\textbf{%s}" if best[s] == m else "%s") % number(cv[s, m]["bic"], 1) for s in SERIES) + r" \\" + (r"\hline" if m == "FIAPARCH" else ""))

    def cell(s, m, k):
        v, e = cv[s, m]["par"][k], cv[s, m]["se"][k]
        return number(v) + (f" ({e:.2f})" if np.isfinite(e) else " (--)")
    for m, k, t in (("FIGARCH", "d", "d"), ("HYGARCH", "d", "d"), ("HYGARCH", "tau", r"\tau"), ("FIAPARCH", "d", "d"), ("FIAPARCH", "gamma", r"\gamma"), ("FIAPARCH", "delta", r"\delta"), ("FIAPARCH", "nu", r"\nu")):
        rows.append(f"$\\widehat{{{t}}}$, {m} & " + " & ".join(cell(s, m, k) for s in SERIES) + r" \\")
    write("models", rows)
    write("rv", [f"{t} & " + " & ".join(f"{rv[h, m]['ratio']:.3f} & " + ("--" if m == "HAR" else number(rv[h, m]["dm"])) for h in (1, 5, 22)) + r" \\" for m, t in
                 (("HAR", "HAR"), ("ARFIMA", "ARFIMA($0,d,0$)"), ("AR", "AR($p$), BIC"), ("RW", "last value"), ("MEAN", "mean of the window"))])

    # ---- values in the text
    A = [gp["abs", s, b][e] for s in SERIES for b in (.5, .6, .7, .8) for e in ("gph", "gsp")]
    Z = [gp["sq", s, b][e] for s in SERIES for b in (.5, .6, .7, .8) for e in ("gph", "gsp")]
    gain = lambda a, b: [cv[s, a]["loglik"] - cv[s, b]["loglik"] for s in SERIES]
    fg, ar = r["SFEfgnacf"], r["SFEarfima"]
    v = {"FgnLow": number(fg[.2]["rho1"]), "FgnHigh": number(fg[.8]["rho1"]), "FgnFifty": number(fg[.8]["rho50"]), "FgnSample": number(fg[.8]["sample50"]),
         "ArfFifty": number(ar[.4]["rho50"]), "ArfSample": number(ar[.4]["sample50"]),
         "SizeArRs": number(100 * te["ar"][0], 0), "PowerRs": number(100 * te["fi2"][1], 0), "PowerVs": number(100 * te["fi2"][2], 0), "PowerLr": number(100 * te["fi2"][3], 0),
         "PowerVsHigh": number(100 * te["fi4"][2], 0), "CritRs": number(te["cv"]["rs"], 3),
         "BiasArWide": number(es["ar", "GSP_0.8"]["bias"]), "BiasArNarrow": number(es["ar", "GSP_0.5"]["bias"]), "ShiftNarrow": number(es["shift", "GSP_0.5"]["bias"]), "ShiftWide": number(es["shift", "GSP_0.8"]["bias"]),
         "Nftse": number(ds["FTSE 100"]["n"], 0), "Nger": number(ds["BAYER"]["n"], 0), "QMin": number(min(ds[s]["q2"] for s in SERIES), 1), "KurtMin": number(min(ds[s]["kurt"] for s in SERIES), 1), "KurtMax": number(max(ds[s]["kurt"] for s in SERIES), 1),
         "BayerMin": number(ds["BAYER"]["min"], 1), "BayerMax": number(ds["BAYER"]["max"], 1),
         "AbsMin": number(min(A)), "AbsMax": number(max(A)), "SqMin": number(min(Z)), "SqMax": number(max(Z)),
         "GainFiMin": number(min(gain("FIGARCH", "GARCH")), 1), "GainFiMax": number(max(gain("FIGARCH", "GARCH")), 1), "GainApMin": number(min(gain("APARCH", "GARCH")), 1), "GainApMax": number(max(gain("APARCH", "GARCH")), 1),
         "GainFapMin": number(min(gain("FIAPARCH", "APARCH")), 1), "GainFapMax": number(max(gain("FIAPARCH", "APARCH")), 1),
         "GammaFtse": number(cv["FTSE 100", "FIAPARCH"]["par"]["gamma"]), "CorrMin": number(min(cv[s, "corr"] for s in SERIES)), "CorrMax": number(max(cv[s, "corr"] for s in SERIES)),
         "RvN": number(rv["n"], 0), "RvFc": number(rv[1, "HAR"]["n"], 0), "RvSat": number(-rv["weekday"][5]), "RvSun": number(-rv["weekday"][6]),
         "RvDmin": number(min(rv["d", b][e] for b in (.5, .6, .7, .8) for e in ("gph", "gsp"))), "RvDmax": number(max(rv["d", b][e] for b in (.5, .6, .7, .8) for e in ("gph", "gsp"))),
         "RvFull": number(rv["full"][0]), "RvLow": number(rv["d_range"][0]), "RvHigh": number(rv["d_range"][1]), "RvAcfOne": number(rv["acf"][1]), "RvAcfFifty": number(rv["acf"][50]), "RvAcfHundred": number(rv["acf"][100]), "RvAcfLast": number(rv["acf"][250]),
         "RvGain": number(100 * (1 - rv[22, "ARFIMA"]["ratio"]), 0), "RvGainDm": number(rv[22, "ARFIMA"]["dm"]), "RvArLoss": number(100 * (rv[22, "AR"]["ratio"] - 1), 0), "RvArDm": number(rv[22, "AR"]["dm"]),
         "RvArMin": str(rv["ar_order"][0]), "RvArMax": str(rv["ar_order"][2]), "RvRtwo": number(100 * rv[22, "ARFIMA"]["r2"], 0), "RvRone": number(100 * rv[1, "ARFIMA"]["r2"], 0)}
    lines = ["% Generated by QuantLets/Ch14/reproduce.py. Do not edit by hand."] + [f"\\newcommand{{\\ChFourteen{k}}}{{{x}}}" for k, x in v.items()]
    (ROOT / "chapter_values.tex").write_text("\n".join(lines) + "\n")
    return v


if __name__ == "__main__":
    for k, x in main().items():
        print(f"ChFourteen{k} = {x}")
