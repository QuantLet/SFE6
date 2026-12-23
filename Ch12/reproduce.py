"""Regenerate Chapter 12 from its independently runnable Quantlets.

Writes chapter_values.tex (macros \\ChTwelve...) and the table bodies tables/*.tex that sfe_12.tex inputs.
"""
from concurrent.futures import ThreadPoolExecutor
import pickle
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "tables"
NAMES = ["SFEacfma1", "SFEacfma2", "SFEacfar1", "SFEacfar2", "SFEpacfar2", "SFEpacfma2", "SFEplotma1", "SFElikma1",
         "SFEmaEstimators", "SFEportmanteau", "SFEarimaFit", "SFEarimaForecast"]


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
    s = f"{value:,.{digits}f}".replace(",", r"\,")
    return s.replace("-", "$-$") if s.startswith("-") else s


def pvalue(p):
    return "$<0.001$" if p < .001 else f"{p:.3f}"


def main():
    TABLES.mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        r = dict(zip(NAMES, pool.map(run, NAMES)))
    lik, mae, port, fit, fc = (r[k] for k in ("SFElikma1", "SFEmaEstimators", "SFEportmanteau", "SFEarimaFit", "SFEarimaForecast"))
    dax, vix, late, res, info = fit["DAX"], fit["VIX"], fit["LATE"], fc["res"], fc["info"]

    # properties that the text states
    assert all(abs(t[1:]).max() < 1e-12 for t in r["SFEacfma1"]["theory"])                 # MA(1): rho_tau = 0, tau > 1
    assert all(abs(t[2:]).max() < 1e-12 for t in r["SFEacfma2"]["theory"] + r["SFEpacfar2"]["theory"])
    assert all(abs(t[2:6]).max() > .05 for t in r["SFEpacfma2"]["theory"])                 # PACF of an MA(2) does not break off
    assert all(abs(t[-1]) < .05 for t in r["SFEpacfma2"]["theory"])                        # ... but decays
    assert lik[20]["gap_true"] < .2 and abs(lik[20]["exact"] - lik[20]["conditional"]) < .02
    for n in (20, 100, 500):
        assert mae[n]["yw"][1] > mae[n]["cond"][1] and abs(mae[n]["cond"][1] / mae[n]["exact"][1] - 1) < .07
    assert mae[500]["yw"][1] / mae[500]["asy"] > 1.9 and abs(mae[500]["cond"][1] / mae[500]["asy"] - 1) < .05
    assert all(port["iid", n, m][0] < .05 < port["iid", n, m][1] for n in (50, 100) for m in (10, 20))
    assert port["garch", 1000, 10][1] > .15 and all(abs(port["garch", 1000, m][2] - .05) < .01 for m in (10, 20))
    assert dax["bic"] == (3, 2) and late["bic"] == (0, 0) and vix["bic"] == (2, 1)
    assert dax["wn"]["p"] < .001 and dax["wn"]["pr"] > .05 and vix["models"][vix["bic"]]["test"]["p"] > .5
    assert all(.998 < res["DAX", 1, h]["ratio"] < 1 and abs(res["DAX", 1, h]["dm"]) < 1 for h in (1, 5, 20))
    assert res["DAX", 5, 1]["dm"] < -1.96
    assert all(res["VIX", p, 20]["ratio"] < res["VIX", p, 5]["ratio"] < res["VIX", p, 1]["ratio"] < 1 for p in (1, 5))

    rows = []
    for noise, title in (("iid", "i.i.d.\\ normal"), ("garch", "GARCH(1,1)")):
        for i, n in enumerate((50, 100, 1000)):
            cells = [f"{v:.3f}" for m in (10, 20) for v in port[noise, n, m]]
            rows.append(f"{title if i == 0 else ''} & {number(n, 0)} & " + " & ".join(cells) + r" \\")
        if noise == "iid":
            rows.append(r"\hline")
    (TABLES / "portmanteau.tex").write_text("\n".join(rows) + "\n")
    rows = [f"{n} & " + " & ".join(number(mae[n][k][j], 3) for j in (0, 1) for k in ("yw", "cond", "exact")) + f" & {mae[n]['asy']:.3f}" + r" \\"
            for n in (20, 100, 500)]
    (TABLES / "maestimators.tex").write_text("\n".join(rows) + "\n")
    rows = []
    for p in range(4):
        cells = []
        for s in (dax, vix):
            low = min(v[1] for v in s["ic"].values())
            cells += [number(s["ic"][p, q][1] - low, 1) for q in range(4)]
        rows.append(f"{p} & " + " & ".join(cells) + r" \\")
    (TABLES / "bic.tex").write_text("\n".join(rows) + "\n")
    rows = []
    for s, title in (("DAX", "DAX return"), ("VIX", "log VIX")):
        for i, h in enumerate((1, 5, 20)):
            a, b = res[s, 1, h], res[s, 5, h]
            rows.append(f"{title if i == 0 else ''} & {h} & {number(a['bench'], 4)} & {number(a['ratio'], 4)} & {number(a['dm'])}"
                        f" & {number(b['ratio'], 4)} & {number(b['dm'])} \\\\")
        if s == "DAX":
            rows.append(r"\hline")
    (TABLES / "forecast.tex").write_text("\n".join(rows) + "\n")

    m32, ar1 = dax["models"][3, 2], vix["models"][1, 0]
    ar_root = min((z for z in m32["roots"][0] if z.imag > 0), key=abs)
    ma_root = min((z for z in m32["roots"][1] if z.imag > 0), key=abs)
    root = lambda z: f"{number(z.real)} \\pm {abs(z.imag):.2f}\\,\\mathrm{{i}}".replace("$-$", "-")
    alpha = float(ar1["params"][1])
    from math import log, exp
    v = {"LikTenExact": number(lik[10]["exact"]), "LikTenCond": number(lik[10]["conditional"]),
         "LikTwentyExact": number(lik[20]["exact"]), "LikTwentyCond": number(lik[20]["conditional"]),
         "MaOutside": number(100 * mae[20]["outside"], 0), "MaRatio": number(mae[500]["yw"][1] / mae[500]["asy"], 1),
         "PortGarch": number(100 * port["garch", 1000, 10][1], 0),
         "PortIidQ": number(100 * port["iid", 50, 20][0], 1), "PortIidLb": number(100 * port["iid", 50, 20][1], 1),
         "Ndax": number(dax["n"], 0), "Nvix": number(vix["n"], 0),
         "DaxQ": number(dax["wn"]["Q"], 1), "DaxQp": pvalue(dax["wn"]["p"]), "DaxQr": number(dax["wn"]["Qr"], 1), "DaxQrp": pvalue(dax["wn"]["pr"]),
         "DaxArCoef": number(dax["models"][1, 0]["params"][1], 3), "DaxRone": number(100 * info["DAX"]["r2"][1]),
         "DaxRfive": number(100 * info["DAX"]["r2"][5]),
         "DaxBicGap": number(dax["ic"][0, 0][1] - dax["ic"][3, 2][1], 1), "DaxArRoot": root(ar_root), "DaxMaRoot": root(ma_root),
         "LateN": number(late["n"], 0), "LateGap": number(late["ic"][3, 2][1] - late["ic"][0, 0][1], 1),
         "VixAic": "ARMA({},{})".format(*vix["aic"]), "VixRho": number(vix["acf"][0], 3),
         "VixPhiOne": number(vix["models"][2, 1]["params"][1], 3), "VixPhiTwo": number(-vix["models"][2, 1]["params"][2], 3),
         "VixTheta": number(-vix["models"][2, 1]["params"][3], 3),
         "VixQp": pvalue(vix["models"][2, 1]["test"]["p"]), "VixSq": number(vix["models"][2, 1]["acf2"][0]),
         "VixAlpha": number(alpha, 3), "VixHalf": number(log(.5) / log(alpha), 0), "VixMean": number(exp(ar1["params"][0]), 1),
         "Origins": number(info["DAX"]["origins"], 0), "OriginsVix": number(info["VIX"]["origins"], 0),
         "GainVixOne": number(100 * (1 - res["VIX", 1, 1]["ratio"]), 1), "GainVixFive": number(100 * (1 - res["VIX", 1, 5]["ratio"]), 1),
         "GainVixTwenty": number(100 * (1 - res["VIX", 1, 20]["ratio"]), 1), "GainVixTwentyFive": number(100 * (1 - res["VIX", 5, 20]["ratio"]), 1),
         "DmVixTwenty": number(res["VIX", 1, 20]["dm"]), "DmVixTwentyFive": number(res["VIX", 5, 20]["dm"]),
         "GainDax": number(100 * (1 - res["DAX", 1, 1]["ratio"])), "LossDax": number(100 * (res["DAX", 5, 1]["ratio"] - 1), 1),
         "DmDaxFive": f"{res['DAX', 5, 1]['dm']:.2f}"}
    lines = ["% Generated by QuantLets/Ch12/reproduce.py. Do not edit by hand."]
    lines += [f"\\newcommand{{\\ChTwelve{k}}}{{{x}}}" for k, x in v.items()]
    (ROOT / "chapter_values.tex").write_text("\n".join(lines) + "\n")
    return v


if __name__ == "__main__":
    for k, x in main().items():
        print(f"ChTwelve{k} = {x}")
