"""Regenerate the figures, table bodies and numbers of Chapter 17 and check the properties that the text states.

Author: Daniel Traian Pele
"""
import pickle
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "tables"
NAMES = ["SFEVaRHAC", "SFEVaRcopulaSIM2ptv", "SFEdynCop", "SFEcopVaRindex", "SFEstaticCop", "SFEtailDep", "SFE3dim", "SFEresDens",
         "SFEplotCop", "SFEfrechet", "SFEgaussCop", "SFEtCop", "SFEclaytonMC", "SFEtMC"]
FIVE = ("Gaussian", "t", "Clayton", "Gumbel", "Survival Gumbel")
SIX = ("Gaussian", "t", "Gumbel", "HAC Gumbel", "Survival Gumbel", "Survival HAC")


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
    s = f"{round(float(value), digits) + 0.:,.{digits}f}".replace(",", r"\,")
    return s.replace("-", "$-$") if s.startswith("-") else s


def pvalue(p):
    return "$<$0.001" if p < .001 else f"{p:.3f}"


def label(f):
    return {"t": "$t$"}.get(f, f)


def write(name, rows):
    (TABLES / f"{name}.tex").write_text("\n".join(rows) + "\n")


def main():
    TABLES.mkdir(exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        r = dict(zip(NAMES, pool.map(run, NAMES)))
    hac, two, dyn, ind, st, td, d3, rd = (r[k] for k in NAMES[:8])
    A, B, T = two["all"], hac["all"], td

    # ---- properties that the text states
    assert all(abs(v - 1 / 3) < 1e-3 for v in r["SFEplotCop"].values()) and r["SFEfrechet"]
    assert all(abs(r[k]["mass"] - 1) < 1e-3 for k in ("SFEgaussCop", "SFEtCop")) and r["SFEtCop"]["corner"][1] > 10 and r["SFEgaussCop"]["corner"][1] < .01
    assert r["SFEclaytonMC"]["lower"] > 10 * r["SFEclaytonMC"]["upper"]
    assert all(o["lower"] > o["upper"] and o["aic"]["t"] < o["aic"]["Gaussian"] for o in T.values())
    z = {k: (o["lower"] - o["upper"]) / o["se"] for k, o in T.items()}
    assert min(z["TKA", "VOW"], z["EWC", "SPY"], z["BTC", "ETH"]) > 1.96 > z["EWG", "EWU"]
    assert T["BTC", "ETH"]["aic"]["Survival Gumbel"] < T["BTC", "ETH"]["aic"]["t"] and all(T[k]["aic"]["Survival Gumbel"] > T[k]["aic"]["t"] for k in T if k != ("BTC", "ETH"))
    for k in "AB":
        f = st[k]["fit"]
        assert min(f, key=lambda n: f[n]["aic"]) == "t" and max(f[n]["pv"] for n in f if n != "t") < .01
        assert all(g[2] + g[3] < 1 and g[3] > g[2] for g in st[k]["garch"]) and all(min(o["dep"]) >= 0 for o in f.values())
    assert st["A"]["fit"]["t"]["pv"] < .05 < st["B"]["fit"]["t"]["pv"]
    for m, o in ind["res"].items():                       # VaR with normal and t margins
        assert abs(o["normal"][0][0]) > abs(o["t"][0][0]) and abs(o["normal"][0][2]) < abs(o["t"][0][2]) and o["normal"][1][1] < .01
        assert abs(o["normal"][0][2] - ind["emp"][2]) > 2.5 * ind["se"][2] and abs(o["t"][0][2] - ind["emp"][2]) < 2 * ind["se"][2]
        assert abs(o["t"][0][1] - ind["emp"][1]) < 2.5 * ind["se"][1]
    q = {m: ind["res"][m]["t"][0][1] for m in ind["res"]}
    assert q["Survival HAC"] < q["t"] < q["Gaussian"] < q["HAC binary"] < q["Gumbel"] and abs(q["Survival HAC"] - ind["emp"][1]) == min(abs(v - ind["emp"][1]) for v in q.values())
    n = A["normal", "t"]["n"]
    assert all(A["normal", f]["hits"][3] > 2 * .001 * n and A["normal", f]["p"][3] < .01 for f in FIVE)
    assert all(A["normal", f]["p"][1] < .01 for f in ("Gaussian", "t", "Gumbel")) and all(A["normal", f]["p"][1] > .2 for f in ("Clayton", "Survival Gumbel"))
    assert all(A["empirical", f]["p"][1] > .1 for f in ("Gaussian", "t", "Gumbel")) and all(A["empirical", f]["p"][1] < .02 and A["empirical", f]["hits"][1] < .01 * n for f in ("Clayton", "Survival Gumbel"))
    assert max(A["normal", f]["hits"][1] for f in FIVE) == A["normal", "Gumbel"]["hits"][1]
    loss = [o["loss"] for o in A.values()]
    assert max(loss) / min(loss) < 1.03
    assert B["Gumbel"]["hits"][1] == B["HAC Gumbel"]["hits"][1] and B["Gumbel"]["p"][1] < .001 and min(B[m]["p"][1] for m in ("Gaussian", "t")) > .2 and max(B[m]["p"][1] for m in ("Survival Gumbel", "Survival HAC")) < .001
    assert hac["corr"] > .99 and hac["pairs"]["TKA/VOW"] > .9 and min(dyn["corr"].values()) > .95
    assert all(abs(c / k[0] - 1) < .003 and abs(z_ / k[0] - 1) < .012 for k, (c, z_, _) in hac["recursive"].items())

    # ---- tables
    pair = {("TKA", "VOW"): "ThyssenKrupp, VW", ("EWG", "EWU"): "Germany, UK", ("EWC", "SPY"): "Canada, US", ("BTC", "ETH"): "bitcoin, ether"}
    write("taildep", [f"{pair[k]} & {number(o['n'], 0)} & {o['tau']:.2f} & {o['nu']:.1f} & {o['lam']:.2f} & {o['lower']:.2f} & {o['upper']:.2f} & {z[k]:.1f} & {o['gauss']:.2f} & {o['tq']:.2f}" + r" \\" for k, o in T.items()])
    rows = []
    for m in ("Gaussian", "t", "Gumbel", "HAC binary", "HAC aggregated", "Survival HAC"):
        rows.append(f"{label(m)} & " + " & ".join(number(v) for k in ("normal", "t") for v in ind["res"][m][k][0]) + r" \\" + (r"\hline" if m == "Survival HAC" else ""))
    rows.append("Empirical & " + " & ".join(number(v) for v in (*ind["emp"], *ind["emp"])) + r" \\")
    rows.append("(standard error) & " + " & ".join(f"({v:.2f})" for v in (*ind["se"], *ind["se"])) + r" \\")
    write("varindex", rows)
    rows = []
    for k, per in (("A", "1997--2007"), ("B", "2017--2026")):
        for i, a in enumerate(("ThyssenKrupp", "Volkswagen")):
            g = st[k]["garch"][i]
            rows.append(f"{per if i == 0 else ''} & {a} & {number(g[0], 3)} & {g[1]:.3f} & {g[2]:.3f} & {g[3]:.3f} & {number(st[k]['mean'][i], 3)} & {st[k]['sd'][i]:.3f} & {st[k]['kurt'][i]:.1f}" + r" \\" + (r"\hline" if k == "A" and i else ""))
    write("garch", rows)
    rows = []
    for k, per in (("A", "1997--2007"), ("B", "2017--2026")):
        for i, f in enumerate(FIVE):
            o = st[k]["fit"][f]
            par = f"{o['p'][0]:.3f}" + (f" ({o['p'][1]:.1f})" if f == "t" else "")
            rows.append(f"{(per, f'$T={number(st[k]['n'], 0)}$')[i] if i < 2 else ''} & {label(f).replace('Survival', 'Surv.')} & {par} & {o['ifm'][0]:.3f} & {o['dep'][0]:.2f} & {o['dep'][1]:.2f} & {o['dep'][2]:.2f} & {number(o['aic'], 0)} & {o['sn']:.3f} & {pvalue(o['pv'])}" + r" \\" + (r"\hline" if k == "A" and i == 4 else ""))
    write("static", rows)

    def back(o, sub):
        return " & ".join(f"{o['hits'][i]} & {pvalue(o['p'][i])}" for i in range(3)) + f" & {o['hits'][3]} & {o['loss']:.4f} & {sub['hits'][1]}" + r" \\"
    rows = []
    for m in ("normal", "empirical"):
        for i, f in enumerate(FIVE):
            rows.append(f"{m if i == 0 else ''} & {label(f)} & {back(A[m, f], two['old'][m, f])}" + (r"\hline" if i == 4 else ""))
    old = two["old"]["normal", "t"]["n"]
    rows.append(" & expected & " + " & & ".join(number(a * n, 0) for a in (.05, .01, .005)) + f" & & {number(.001 * n, 0)} & & {number(.01 * old, 0)}" + r" \\")
    write("two", rows)
    write("three", [f"{label(m)} & {back(B[m], hac['old'][m])}" + (r"\hline" if m == SIX[-1] else "") for m in SIX] + ["expected & " + rows[-1].split("expected & ")[1]])

    # ---- values in the text
    H = hac["recursive"]
    v = {"IndN": number(ind["n"], 0), "IndNu": number(ind["nu"], 1), "IndTnuA": number(ind["tnu"][0]), "IndTnuB": number(ind["tnu"][1]), "IndTnuC": number(ind["tnu"][2]), "IndTnuD": number(ind["tnu"][3]),
         "ThA": number(ind["nodes"]["HAC binary"][0]), "ThB": number(ind["nodes"]["HAC binary"][1]), "ThC": number(ind["nodes"]["HAC binary"][2]), "ThAgg": number(ind["nodes"]["HAC aggregated"][0]), "ThSimple": number(ind["gumbel"]),
         "IndEmp": number(ind["emp"][1]), "IndSe": number(ind["se"][1]), "IndMcSe": number(max(o["t"][1][1] for o in ind["res"].values()), 3),
         "BtcL": number(T["BTC", "ETH"]["lower"]), "BtcU": number(T["BTC", "ETH"]["upper"]), "BtcG": number(T["BTC", "ETH"]["gauss"]),
         "RollN": number(n, 0), "TauMin": number(dyn["min"][0]), "TauMax": number(dyn["max"][0]), "NuMed": number(dyn["nu"][1], 0), "CorrMin": number(min(dyn["corr"].values())),
         "Below": f"{rd['ThyssenKrupp']['below']} and {rd['Volkswagen']['below']}", "BelowExp": number(rd["Volkswagen"]["expected"], 1),
         "PairShare": number(100 * hac["pairs"]["TKA/VOW"], 0), "TauMT": number(hac["tau"][0][1]), "TauMV": number(hac["tau"][0][2]), "TauTV": number(hac["tau"][1][2]),
         "HitGN": str(A["normal", "Gaussian"]["hits"][1]), "HitUN": str(A["normal", "Gumbel"]["hits"][1]), "HitSN": str(A["normal", "Survival Gumbel"]["hits"][1]), "HitGE": str(A["empirical", "Gaussian"]["hits"][1]), "HitTE": str(A["empirical", "t"]["hits"][1]),
         "HitSE": str(A["empirical", "Survival Gumbel"]["hits"][1]), "HitCE": str(A["empirical", "Clayton"]["hits"][1]), "HitExp": number(.01 * n, 0), "MeanTE": number(-A["empirical", "t"]["mean"], 1), "MeanSE": number(-A["empirical", "Survival Gumbel"]["mean"], 1), "MeanGN": number(-A["normal", "Gaussian"]["mean"], 1),
         "HacHit": str(B["HAC Gumbel"]["hits"][1]), "HacS": str(B["Survival HAC"]["hits"][1]), "HacG": str(B["Gaussian"]["hits"][1]), "HacT": str(B["t"]["hits"][1]),
         "RecBelow": number(100 * H[1.25, 2.][2], 0), "RecMax": number(100 * max(abs(z_ / k[0] - 1) for k, (_, z_, _) in H.items()), 1)}
    lines = ["% Generated by QuantLets/Ch17/reproduce.py. Do not edit by hand."] + [f"\\newcommand{{\\ChSeventeen{k}}}{{{x}}}" for k, x in v.items()]
    (ROOT / "chapter_values.tex").write_text("\n".join(lines) + "\n")
    return v


if __name__ == "__main__":
    for k, x in main().items():
        print(f"ChSeventeen{k} = {x}")
