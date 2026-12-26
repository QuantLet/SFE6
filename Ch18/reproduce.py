"""Regenerate the figures, table bodies and numbers of Chapter 18 and check the properties that the text states.

Author: Daniel Traian Pele
"""
import os
import pickle
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "tables"
NAMES = ["SFEvarEVTbacktest", "SFEhillquantile", "SFEreturnLevel", "SFEextremalIndex", "SFEthreshold", "SFEtailGEV", "SFEtailGPareto", "SFEMeanExcessFun",
         "SFEportlogreturns", "SFEportfolio", "SFEdenport", "SFEevtexample", "SFEevt1", "SFEevt2", "SFEgpdist", "SFEclose"]
LAST = "SFEvarEVTparams"                    # reads the parameters that SFEvarEVTbacktest saves


def run(name):
    """Run a Quantlet in its own process and return the result of its main()."""
    code = ("import sys, pickle\n"
            "if __name__ == '__main__':\n"
            "    sys.path.insert(0, sys.argv[1])\n"
            f"    import {name}\n"
            f"    sys.stdout.buffer.write(pickle.dumps({name}.main()))\n")
    r = subprocess.run([sys.executable, "-B", "-c", code, str(ROOT / name)], capture_output=True, env={**os.environ, "OMP_NUM_THREADS": "1"})
    if r.returncode:
        raise RuntimeError(f"{name}: {r.stderr.decode()[-2000:]}")
    return pickle.loads(r.stdout)


def number(value, digits=2):
    s = f"{round(float(value), digits) + 0.:,.{digits}f}".replace(",", r"\,")
    return s.replace("-", "$-$") if s.startswith("-") else s


def pvalue(p):
    return "$<$0.001" if p < .001 else f"{p:.3f}"


def write(name, rows):
    (TABLES / f"{name}.tex").write_text("\n".join(rows) + "\n")


def main():
    TABLES.mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        r = dict(zip(NAMES, pool.map(run, NAMES)))
    r[LAST] = run(LAST)
    bt, hq, rl, ei, th, gev, gpd, me, plr, pf, den, ex = (r[k] for k in NAMES[:12])
    P, S, B = (bt[k]["models"] for k in ("portfolio", "GSPC", "BTC"))
    est, se = hq["portfolio"]["est"], hq["portfolio"]["se"]
    par = r[LAST]

    # ---- properties that the text states
    stocks = ("Bayer", "BMW", "Siemens", "Volkswagen")
    assert max(stocks, key=lambda n: plr[n]["sd"]) == "Volkswagen" and all(plr["Portfolio"]["sd"] < plr[n]["sd"] for n in stocks) and plr["BMW"]["outside"] == 0
    assert all(plr[n]["mean"] > 0 for n in (*stocks, "Portfolio")) and plr["Portfolio"]["kurt"] > 10 and plr["clipped"] == 4
    assert plr["Portfolio"]["minday"] == "2020-03-12" and plr["Portfolio"]["maxday"] == plr["Volkswagen"]["maxday"] == "2008-10-27"
    assert all(abs(m - 1) < 1e-5 for m in r["SFEevt1"]["mass"]) and r["SFEevt2"]["Gumbel and Gumbel"] < 1.36 / 500 ** .5 < min(v for k, v in r["SFEevt2"].items() if k != "Gumbel and Gumbel")
    assert gev["distance"] < 1.36 / 341 ** .5 and gpd["distance"] < 1.36 / 342 ** .5 and ex["exceed"] == 10 and ex["blocks"] == 5
    for o in hq.values():                                   # static estimates, all four series
        e, s = o["est"], o["se"]
        assert e["normal"][1] < e["empirical"][1] - 1.5 * s["empirical"][1] and e["block maxima"][1] < e["block maxima, index"][1] and o["index"] < .75
        assert all(abs(e["POT"][j] - e["empirical"][j]) < s["empirical"][j] for j in (1, 2, 3)) and e["Hill"][2] > max(e["POT"][2], e["empirical"][2]) and abs(e["Hill"][1] - e["empirical"][1]) < s["empirical"][1]
        assert e["POT"][0] < e["Hill"][0] and abs(e["block maxima, index"][1] - e["empirical"][1]) < abs(e["block maxima"][1] - e["empirical"][1])
    assert est["POT"][0] < 1.96 * se["POT"][0] and hq["GSPC"]["est"]["POT"][0] > 1.96 * hq["GSPC"]["se"]["POT"][0]
    assert th["potvar"][1] - th["potvar"][0] < .3 and th["hillvar"][1] > 2 * th["hillvar"][0] and th["pot"][1] < .12
    assert rl["gamma"] > 1.96 * rl["se"] and rl["period_low"] < rl["period_old"] < rl["period_high"]
    for M in (P, S, B):
        assert M["GARCH POT"]["p"][0] > .05 and min(M["GARCH POT"]["p"]) > .05 and max(M["normal"]["p"][1:]) < .001 and max(M["GARCH normal"]["p"][1:]) < .001 and M["block maxima"]["p"][0] < .001
    assert all(P[m]["ind"] < .01 for m in ("normal", "empirical", "block maxima", "POT", "Hill")) and all(P[m]["ind"] > .05 for m in ("GARCH normal", "GARCH empirical", "GARCH POT"))
    assert all([m for m in M if min(M[m]["p"]) > .05].count("GARCH POT") for M in (P, S, B)) and [m for m in S if min(S[m]["p"]) > .05] == ["GARCH POT"]
    assert min(M["Hill"]["es"] for M in (P, S, B)) > .89 and all(M["Hill"]["es"] < .92 and M["normal"]["es"] > 1.19 for M in (P, S, B)) and S["GARCH POT"]["ind"] < .01
    assert ei["losses"]["intervals95"] < ei["losses"]["blocks95"] < .7 and min(ei["GARCH residuals"].values()) > .9 and abs(ei["arch"] - .832) < .003

    assert gpd["old_equal"] < .1 and gpd["old_shares"] > .25

    # ---- tables
    write("summary", [f"{n} & " + " & ".join(number(plr[n][k]) for k in ("min", "max")) + " & " + " & ".join(number(plr[n][k], 3) for k in ("mean", "median")) + f" & {number(plr[n]['sd'])} & {number(plr[n]['kurt'], 1)}" + r" \\"
                      + (r"\hline" if n == "Volkswagen" else "") for n in (*stocks, "Portfolio")])
    rows = []
    for name, lab in (("portfolio", "portfolio"), ("GSPC", r"S\&P 500"), ("BTC", "bitcoin")):
        o = hq[name]
        for i, m in enumerate(o["est"]):
            c = [f"{number(a)} & ({b:.2f})" if a == a else " & " for a, b in zip(o["est"][m], o["se"][m])]
            rows.append(f"{(lab, f'$n={number(o['n'], 0)}$', rf'$\hat{{\delta}}={o['index']:.2f}$')[i] if i < 3 else ''} & {m.replace(', index', ', $\\hat{\\delta}$')} & " + " & ".join(c) + r" \\" + (r"\hline" if i == 5 and name != "BTC" else ""))
    write("estimates", rows)
    rows = []
    for i, m in enumerate(P):
        o = P[m]
        rows.append(f"{m.replace(', index', ', $\\hat{\\delta}$')} & " + " & ".join(f"{a} & {pvalue(b)}" for a, b in zip(o["N"], o["p"])) + f" & {pvalue(o['ind'])} & {o['es']:.2f} & {S[m]['N'][1]} & {pvalue(S[m]['p'][1])} & {B[m]['N'][1]} & {pvalue(B[m]['p'][1])}" + r" \\" + (r"\hline" if i in (5, 8) else ""))
    T = {k: bt[k]["T"] for k in ("portfolio", "GSPC", "BTC")}
    rows.append("expected & " + " & & ".join(number(a * T["portfolio"], 0) for a in (.05, .01, .005)) + f" & & & 1.00 & {number(.01 * T['GSPC'], 0)} & & {number(.01 * T['BTC'], 0)} &" + r" \\")
    write("backtest", rows)

    # ---- values in the text
    c, sm = ei["clusters"], bt["small"]
    v = {"N": number(r["SFEclose"]["n"], 0), "Ret": number(plr["Bayer"]["n"], 0), "SdV": number(plr["Volkswagen"]["sd"]), "SdP": number(plr["Portfolio"]["sd"]), "MinP": number(-plr["Portfolio"]["min"], 1), "MaxP": number(plr["Portfolio"]["max"], 1),
         "MaxV": number(plr["Volkswagen"]["max"], 1), "Below": str(pf["below4"]), "BelowExp": number(pf["expected4"], 1), "Above": str(den["above6"]), "AboveExp": number(den["normal6"], 1),
         "GevG": number(gev[20]["gamma"]), "GevS": number(gev[20]["se"]), "GevN": str(gev[20]["blocks"]), "GevGb": number(gev[120]["gamma"]), "GevSb": number(gev[120]["se"]), "GevNb": str(gev[120]["blocks"]),
         "GevV": number(est["block maxima"][1]), "GevVi": number(est["block maxima, index"][1]), "EmpV": number(est["empirical"][1]), "EmpVx": number(est["empirical"][2]), "Index": number(hq["portfolio"]["index"]),
         "PotK": str(gpd["k"]), "PotU": number(gpd["u"]), "PotG": number(gpd["gamma"]), "PotS": number(gpd["se"]), "PotB": number(gpd["beta"]), "PotV": number(gpd["var99"]), "PotVx": number(gpd["var999"]), "PotE": number(gpd["es99"]), "OldEqual": number(gpd["old_equal"]), "OldShares": number(gpd["old_shares"]), "OldMax": number(gpd["old_shares_max"], 0),
         "HillG": number(est["Hill"][0]), "HillVx": number(est["Hill"][2]), "PotSb": number(se["POT"][0]), "NormV": number(est["normal"][1]), "NormVx": number(est["normal"][2]),
         "ThPotLo": number(th["pot"][0]), "ThPotHi": number(th["pot"][1]), "ThHillLo": number(th["hill"][0]), "ThHillHi": number(th["hill"][1]), "ThVarLo": number(th["potvar"][0], 1), "ThVarHi": number(th["potvar"][1], 1), "ThHvarLo": number(th["hillvar"][0], 1), "ThHvarHi": number(th["hillvar"][1], 1),
         "RlN": str(rl["years"]), "RlG": number(rl["gamma"]), "RlS": number(rl["se"]), "RlTen": number(rl["level10"], 1), "RlFifty": number(rl["level50"], 1), "RlFiftyLo": number(rl["low50"], 1), "RlFiftyHi": number(rl["high50"], 1), "Crash": number(rl["crash"], 1),
         "Period": number(rl["period"], 0), "PeriodLo": number(rl["period_low"], 0), "PeriodHi": number(round(rl["period_high"], -1), 0), "PeriodOld": number(rl["period_old"], 0),
         "BtN": number(T["portfolio"], 0), "BtNs": number(T["GSPC"], 0), "BtNb": number(T["BTC"], 0), "HitPot": str(P["POT"]["N"][1]), "HitGp": str(P["GARCH POT"]["N"][1]), "HitExp": number(.01 * T["portfolio"], 0), "HitBm": str(P["block maxima"]["N"][0]), "HitBmExp": number(.05 * T["portfolio"], 0),
         "HitBmi": str(P["block maxima, index"]["N"][0]), "HitSpot": str(S["POT"]["N"][1]), "HitSgp": str(S["GARCH POT"]["N"][1]), "HitSexp": number(.01 * T["GSPC"], 0),
         "CrisisPot": str(bt["crisis"]["POT"]), "CrisisGp": str(bt["crisis"]["GARCH POT"]), "CrisisExp": number(.01 * bt["crisis"]["days"], 1), "RangePotLo": number(bt["range"][0], 1), "RangePotHi": number(bt["range"][2], 1), "RangeGpLo": number(bt["range"][1], 1), "RangeGpHi": number(bt["range"][3], 1),
         "SmallLo": number(sm["gamma"][0], 1), "SmallHi": number(sm["gamma"][2], 1), "SmallN": str(sm["N"]), "SmallExp": number(.05 * sm["T"], 0),
         "ParPotLo": number(par["pot"][0]), "ParPotHi": number(par["pot"][1]), "ParGevLo": number(par["gev"][0]), "ParGevHi": number(par["gev"][1]), "ParHillLo": number(par["hill"][0]), "ParHillHi": number(par["hill"][1]),
         "EiB": number(ei["losses"]["blocks95"]), "EiI": number(ei["losses"]["intervals95"]), "EiZ": number(min(ei["GARCH residuals"].values())), "ClN": str(c["n"]), "ClG": number(c["gamma"]), "ClS": number(c["se"]), "ClSize": number(c["size"], 1), "Arch": number(ei["arch"])}
    lines = ["% Generated by QuantLets/Ch18/reproduce.py. Do not edit by hand."] + [f"\\newcommand{{\\ChEighteen{k}}}{{{x}}}" for k, x in v.items()]
    (ROOT / "chapter_values.tex").write_text("\n".join(lines) + "\n")
    return v


if __name__ == "__main__":
    for k, x in main().items():
        print(f"ChEighteen{k} = {x}")
