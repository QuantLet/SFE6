"""Regenerate the figures, table bodies and numbers of Chapter 19 and check the properties that the text states.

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
NAMES = ["SFEnncrypto", "SFElstmvol", "SFEnnvar", "SFEnncurse", "SFEnnfit", "SFEvanishing", "SFEnnarch", "SFEnnjpyusd", "SFEdescgrad", "SFEerrorsurf", "SFEactivation"]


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
    with ThreadPoolExecutor(2) as pool:                         # each Quantlet uses up to eight processes
        r = dict(zip(NAMES, pool.map(run, NAMES)))
    cr, lv, va, cu, fi, vg, ar, jp, gd = (r[k] for k in NAMES[:9])

    # ---- properties that the text states
    ls, st = ({H: fi[H, k] for H in (1, 2, 3, 4, 6, 8, 12, 16, 20)} for k in (1500, 60))
    assert min(ls, key=lambda H: ls[H]["median"]) == 4 and ls[20]["median"] > 10 * ls[4]["median"] and max(ls[H]["max"] for H in ls) > 100 and max(st[H]["max"] for H in (8, 12, 16, 20)) < .15
    assert all(ls[a]["rss"] > ls[b]["rss"] for a, b in zip((1, 2, 3, 4, 6, 8, 12, 16), (2, 3, 4, 6, 8, 12, 16, 20))) and ls[20]["rss"] < .19 and st[20]["bias2"] < st[4]["bias2"] < st[1]["bias2"]
    for f in ("index", "additive"):
        assert cu[f, 1]["kernel"] < cu[f, 1]["network"] and all(cu[f, p]["network"] < cu[f, p]["kernel"] for p in (2, 3, 5, 10, 20))
    assert cu["index", 20]["network"] < .5 and cu["additive", 20]["network"] > .9 and cu["index", 20]["kernel"] > .9
    assert vg["accuracy LSTM, forget bias 5, 80"] > .97 and max(vg[f"accuracy {k}, 80"] for k in ("RNN, scale 0.7", "RNN, scale 1.1", "LSTM, forget bias 1")) < .85
    assert jp["random walk"]["rmse"] < min(jp[m]["rmse"] for m in ("AR(3), returns", "network, returns", "network, levels")) and jp["network, levels"]["dm"] > 5 and max(abs(jp[m]["dm"]) for m in ("AR(3), returns", "network, returns")) < 1.96
    M = ("HAR, logs", "linear, 22 lags", "network, HAR variables", "network, 22 lags", "LSTM", "mean of the five")
    assert max(M, key=lambda m: lv[1, m]["r2"]) == max(M, key=lambda m: lv[5, m]["r2"]) == "linear, 22 lags" and all(lv[1, m]["dm_linear"] > 1.96 for m in M if m != "linear, 22 lags") and abs(lv[1, "network, 22 lags"]["dmq_linear"]) < 1.96
    S = ("logistic regression", "feedforward network", "recurrent network", "LSTM")
    assert all(cr[m]["growth"] < cr["always yes"]["growth"] and cr[m]["accuracy"] < 50 and cr[m]["first_year"] == 0 and cr[m]["better"] < 22 for m in S) and max(cr[m]["sharpe"] for m in S) < cr["bitcoin"]["sharpe"]
    assert cr["selection"]["best_first"] > cr["selection"]["mean_first"] + 10 and cr["selection"]["best_second"] < 50
    assert ar["difference"]["negative"] > 0 and ar["residuals"]["negative"] > 0 and ar["likelihood"]["dm"] > 1.96 and abs(ar["memory"]["dm"]) < 1.96
    assert va["S&P 500", .05, "linear quantile"]["dm"] < -1.96 and all(va[s, a, "quantile network"]["dm"] > 0 for s in ("BMW", "S&P 500") for a in (.01, .05))
    assert all(va["S&P 500", .01, m]["p"] < .05 for m in ("GARCH, normal", "GARCH, empirical", "network, normal", "network, empirical", "quantile network", "linear quantile"))
    assert not any(va[s, a, m]["dm"] < -1.96 for s in ("BMW", "S&P 500") for a in (.01, .05) for m in ("network, normal", "network, empirical", "quantile network"))

    # ---- tables
    d = lambda x, k=2: "--" if x != x else number(x, k)
    write("jpyusd", [f"{m} & {number(jp[m]['rmse'], 3)} & {d(100 * jp[m]['r2'], 2)} & {d(jp[m]['dm'])} & {d(100 * jp[m]['hit'], 1)} & {number(jp[m]['rmse_early'], 3)} & {number(jp[m]['rmse_late'], 3)}" + r" \\" for m in ("random walk", "AR(3), returns", "network, returns", "network, levels")])
    write("volatility", [f"{m} & " + " & ".join(f"{number(100 * lv[h, m]['r2'], 1)} & {d(lv[h, m]['dm_linear'], 1)} & {number(lv[h, m]['qlike'], 3)} & {d(lv[h, m]['dmq_linear'], 1)}" for h in (1, 5)) + r" \\" for m in M])
    lab = {"always yes": "all coins"}
    write("crypto", [f"{lab.get(m, m)} & {d(cr[m].get('accuracy', float('nan')), 1)} & {d(cr[m].get('precision', float('nan')), 1)} & {number(cr[m]['invested'], 0)} & {number(cr[m]['growth'], 0)} & {number(cr[m]['sharpe'])} & {number(cr[m]['drawdown'], 0)} & {d(cr[m]['t'])} & {'--' if m == 'always yes' else cr[m]['better']}" + r" \\" + (r"\hline" if m == "LSTM" else "") for m in (*S, "last 90 days", "always yes", "bitcoin")])
    names = {"difference": r"three lags, $\hat{g}_G-\hat{f}_H^2$", "residuals": "three lags, squared residuals", "likelihood": "three lags, likelihood", "memory": "with memory, likelihood", "GARCH": "GARCH(1,1)"}
    write("arch", [f"{names[m]} & {number(ar[m]['negative'], 1)} & {number(ar[m]['loss'], 3)} & {d(ar[m]['dm'])} & {number(ar[m]['ratio'])}" + r" \\" for m in names])
    rows = []
    for i, m in enumerate(("GARCH, normal", "GARCH, empirical", "network, normal", "network, empirical", "linear quantile", "quantile network")):
        rows.append(m + "".join(f" & {va[s, a, m]['N']} & {pvalue(va[s, a, m]['p'])} & {number(va[s, a, m]['loss'], 2)} & {d(va[s, a, m]['dm'], 1)}" for s in ("BMW", "S&P 500") for a in (.01, .05)) + r" \\" + (r"\hline" if i in (1, 3, 5) else ""))
    rows.append("expected" + "".join(f" & {number(a * va[s]['n'], 0)} & & &" for s in ("BMW", "S&P 500") for a in (.01, .05)) + r" \\")
    write("var", rows)

    # ---- values in the text
    se, L = cr["selection"], "linear, 22 lags"
    v = {"FitTwo": number(ls[2]["median"], 3), "FitFour": number(ls[4]["median"], 3), "FitTwenty": number(ls[20]["median"], 2), "FitMax": number(max(ls[H]["max"] for H in ls), 0), "FitStop": number(st[20]["median"], 3),
         "CurNfive": number(cu["index", 5]["network"]), "CurKfive": number(cu["index", 5]["kernel"]), "CurNtwenty": number(cu["index", 20]["network"]), "CurKtwenty": number(cu["index", 20]["kernel"]), "CurAtwenty": number(cu["additive", 20]["network"]),
         "GdA": number(gd["gradient descent"][1]), "GdB": number(gd["gradient descent"][2]), "GdStart": number(gd["gradient descent"][0]), "GdAdam": number(gd["Adam"][1]),
         "VgLstm": number(100 * vg["accuracy LSTM, forget bias 5, 80"], 0), "VgLstmOne": number(100 * vg["accuracy LSTM, forget bias 1, 80"], 0), "VgRnn": number(100 * vg["accuracy RNN, scale 1.1, 80"], 0), "VgRnnSmall": number(100 * vg["accuracy RNN, scale 0.7, 80"], 0),
         "JpN": number(jp["n_test"], 0), "JpMax": number(jp["max_train"], 1), "JpMaxTest": number(jp["max_test"], 1), "JpRsq": number(100 * jp["old_r2_levels"], 1), "JpRw": number(jp["random walk"]["rmse"], 2), "JpLev": number(jp["network, levels"]["rmse"], 2),
         "LvN": number(lv[1, L]["n"], 0), "LvHar": number(100 * lv[1, "HAR, logs"]["r2"], 0), "LvLin": number(100 * lv[1, L]["r2"], 0), "LvNet": number(100 * lv[1, "network, 22 lags"]["r2"], 0), "LvLstm": number(100 * lv[1, "LSTM"]["r2"], 0),
         "CrN": str(cr["n"]), "CrF": str(cr["n_forecasts"]), "CrRise": number(100 * cr["rise"], 0), "CrAll": number(cr["always yes"]["growth"], 0), "CrAllFirst": number(cr["always yes"]["first_year"], 0), "CrDraw": number(cr["always yes"]["drawdown"], 0), "CrBtcSharpe": number(cr["bitcoin"]["sharpe"]),
         "CrAccLo": number(min(cr[m]["accuracy"] for m in S), 0), "CrAccHi": number(max(cr[m]["accuracy"] for m in S), 0), "CrEnd": {6: "six"}[cr["coins_end"]],
         "SelMean": number(se["mean_first"], 0), "SelBest": number(se["best_first"], 0), "SelNext": number(se["best_second"], 0), "SelYes": number(se["yes_first"], 0), "SelYesNext": number(se["yes_second"], 0),
         "ArN": number(ar["n"], 0), "ArNeg": number(ar["difference"]["negative"], 1), "ArNegRes": number(ar["residuals"]["negative"], 1), "ArCorr": number(ar["memory"]["corr"]),
         "VaDm": number(va["S&P 500", .05, "linear quantile"]["dm"], 1)}
    lines = ["% Generated by QuantLets/Ch19/reproduce.py. Do not edit by hand."] + [f"\\newcommand{{\\ChNineteen{k}}}{{{x}}}" for k, x in v.items()]
    (ROOT / "chapter_values.tex").write_text("\n".join(lines) + "\n")
    return v


if __name__ == "__main__":
    for k, x in main().items():
        print(f"ChNineteen{k} = {x}")
