"""Regenerate the figures, table bodies and numbers of Chapter 16 and check the properties that the text states.

Author: Daniel Traian Pele
"""
import pickle
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "tables"
NAMES = ["SFEVaRmodels", "SFEVaRbank", "SFEVaRqqplot", "SFEVaRtimeplot2", "SFEVaResTest", "SFEtrafficLight"]
MODELS = ("RMA", "EMA", "HS", "GARCH-N", "GARCH-t", "FHS")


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


def pvalue(p):
    return "$<$0.001" if p < .001 else f"{p:.3f}"


def write(name, rows):
    (TABLES / f"{name}.tex").write_text("\n".join(rows) + "\n")


def main():
    TABLES.mkdir(exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        r = dict(zip(NAMES, pool.map(run, NAMES)))
    vm, vb, qq, tp, es, tl = (r[k] for k in NAMES)
    cross = {(y, m): sum(vb[y][m]) for y in ("1994", "1995", "2022") for m in ("RMA", "EMA")}
    under = {k: 100 * (qq[k]["sd"] * 2.3263 - 1) for k in qq}

    # ---- properties that the text states
    for y in ("1994", "2022"):
        assert cross[y, "RMA"] > 10 > cross[y, "EMA"] and under[y, "RMA"] > 2 * under[y, "EMA"]
        assert es[y, "RMA"]["t"] > 2.33 and es[y, "EMA"]["t"] < 1.645 and es[y, "EMA"]["t20"] < 1.645
        assert all(es[y, m]["sd"] > es["t20"][1] for m in ("RMA", "EMA"))
        assert all(qq[y, m]["max"] > 1 and qq[y, m]["min"] < -1 for m in ("RMA", "EMA"))
    assert cross["1995", "RMA"] < cross["1995", "EMA"]
    assert abs((es["2022", "RMA"]["N"] - .2 * es["2022", "RMA"]["n"]) / (.16 * es["2022", "RMA"]["n"]) ** .5 - 5) < .5
    assert min(es["all", m]["t"] for m in ("RMA", "EMA")) > 4.5 and es["all", "RMA"]["t20"] < es["all", "EMA"]["t20"] < 2
    assert tp["RMA"]["p"] < 1e-4 and tp["EMA"]["p"] > .2 and max(abs(tp[m]["hits"] - .2 * tp[m]["n"]) for m in ("RMA", "EMA")) < 13
    assert tl["region"] == (1, 6) and tl["RMA"]["red"] > 10 * tl["EMA"]["red"] and tl["EMA"]["green"] < tl["RMA"]["green"] < .7
    assert abs(tl["iid"]["EMA"][0] - .013) < 2e-4 and tl["iid"]["RMA"][0] < .0105
    P = ("bonds", "stocks", "bitcoin")
    for n in P:
        q = vm[n]
        for m in ("RMA", "EMA", "GARCH-N"):
            assert q[m]["p_uc"] < .01 and q[m]["es"] > 3 and 1.35 < 100 * q[m]["hits"] / q[m]["n"] < 2.75
        for m in ("HS", "GARCH-t", "FHS"):
            assert q[m]["p_uc"] > .1
        assert all(abs(q[m]["es"]) < 1.96 and q[m]["p_ind"] > .1 for m in ("GARCH-t", "FHS") if (n, m) != ("bitcoin", "GARCH-t"))
        assert abs(q["GARCH-t"]["es"]) < 1.96 and max(q["GARCH-t"]["fz"], q["FHS"]["fz"]) < min(q[m]["fz"] for m in ("RMA", "EMA", "HS", "GARCH-N"))
    assert vm["bitcoin"]["GARCH-t"]["p_ind"] < .01 and vm["bonds"]["HS"]["p_ind"] < .05 and vm["stocks"]["HS"]["p_ind"] < .01 and vm["bitcoin"]["HS"]["p_ind"] > .1
    assert all(vm[n][m]["dm"] < -2.3 for n in ("bonds", "stocks") for m in ("GARCH-t", "FHS"))
    assert vm["covid"]["RMA"] >= vm["covid"]["HS"] >= 2 * vm["covid"]["FHS"]

    # ---- tables
    write("traffic", [f"{100 * p:.1f} & " + " & ".join(f"{100 * x:.1f}" for x in (*q, tl["power1000"][p])) + r" \\" for p, q in tl["table"].items()])
    rows = []
    for y in ("1994", "2022", "all"):
        for m in ("EMA", "RMA"):
            q = es[y, m]
            rows.append(f"{({'all': '1987--2026'}.get(y, y)) if m == 'EMA' else ''} & {m} & {number(q['n'], 0) if m == 'EMA' else ''} & {number(q['N'], 0)} & {q['theta']:.2f} & {q['sd']:.2f} & {number(q['t'])} & {number(q['t20'])} & {number(q['t1'])} & {number(q['t201'])}" + r" \\" + (r"\hline" if m == "RMA" and y != "all" else ""))
    write("estest", rows)
    rows = []
    for n in P:
        for i, m in enumerate(MODELS):
            q = vm[n][m]
            first = n if i == 0 else f"$n={number(q['n'], 0)}$" if i == 1 else ""
            rows.append(f"{first} & {m.replace('-t', '-$t$')} & {q['hits']} & {100 * q['hits'] / q['n']:.2f} & {pvalue(q['p_uc'])} & {pvalue(q['p_ind'])} & {q['hits25']} & {number(q['es'])} & {q['fz']:.3f} & {'' if m == 'EMA' else number(q['dm'])}" + r" \\" + (r"\hline" if i == 5 and n != "bitcoin" else ""))
    write("models", rows)

    # ---- values in the text
    T = tl["table"]
    v = {"FalseAlarm": number(100 * (1 - T[.01][0]), 1), "MissTwo": number(100 * T[.02][0], 0), "PowerTwo": number(100 * T[.02][3], 0), "Size": number(100 * T[.01][3], 1), "PowerTwoLong": number(100 * tl["power1000"][.02], 0),
         "IidRma": number(100 * tl["iid"]["RMA"][0]), "IidEma": number(100 * tl["iid"]["EMA"][0]),
         "ThetaT": number(es["t20"][0]), "SigmaT": number(es["t20"][1]), "SigmaN": number(es["normal"][1]), "ThetaDiff": number(100 * (es["t20"][0] / es["normal"][0] - 1), 0),
         "NuRmaC": number(es["2022", "RMA"]["N"], 0), "NuN": number(es["all", "RMA"]["n"], 0), "TtEma": number(es["all", "EMA"]["t20"]), "TtRma": number(es["all", "RMA"]["t20"]),
         "ClusterRma": str(tp["RMA"]["hits"]), "ClusterEma": str(tp["EMA"]["hits"]), "ClusterExp": number(.2 * tp["RMA"]["n"], 0), "ClusterRmaMin": number(100 * tp["RMA"]["min"], 0), "ClusterRmaMax": number(100 * tp["RMA"]["max"], 0),
         "ClusterQ": str(tp["RMA"]["quarters"]), "ClusterRmaChi": number(tp["RMA"]["chi2"], 1), "ClusterEmaChi": number(tp["EMA"]["chi2"], 1), "ClusterEmaP": number(tp["EMA"]["p"]),
         "GreenRma": number(100 * tl["RMA"]["green"], 0), "GreenEma": number(100 * tl["EMA"]["green"], 0), "RedRma": number(100 * tl["RMA"]["red"], 1), "MaxRma": str(tl["RMA"]["max"]),
         "RateRma": number(100 * tl["RMA"]["hits"] / tl["RMA"]["n"]), "RateEma": number(100 * tl["EMA"]["hits"] / tl["EMA"]["n"]),
         "CovidN": str(vm["covid"]["n"]), "CovidHs": str(vm["covid"]["HS"]), "CovidRma": str(vm["covid"]["RMA"]), "CovidFhs": str(vm["covid"]["FHS"]),
         "EsEma": number(vm["stocks"]["EMA"]["mean_es"], 1), "EsFhs": number(vm["stocks"]["FHS"]["mean_es"], 1)}
    for a, y in (("A", "1994"), ("B", "1995"), ("C", "2022")):
        for b, m in (("Rma", "RMA"), ("Ema", "EMA")):
            v[f"Cross{b}{a}"] = str(cross[y, m])
            if a != "B":
                v[f"Sd{b}{a}"], v[f"Under{b}{a}"] = number(qq[y, m]["sd"]), number(under[y, m], 0)
        v[f"WorstRma{a}"] = number(vb[y]["worstRMA"], 1)
    lines = ["% Generated by QuantLets/Ch16/reproduce.py. Do not edit by hand."] + [f"\\newcommand{{\\ChSixteen{k}}}{{{x}}}" for k, x in v.items()]
    (ROOT / "chapter_values.tex").write_text("\n".join(lines) + "\n")
    return v


if __name__ == "__main__":
    for k, x in main().items():
        print(f"ChSixteen{k} = {x}")
