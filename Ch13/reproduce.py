"""Regenerate Chapter 13 from its independently runnable Quantlets.

Writes chapter_values.tex (macros \\ChThirteen...) and the table bodies tables/*.tex that sfe_13.tex inputs, and checks the
statements that the text makes about the results.
"""
from concurrent.futures import ThreadPoolExecutor
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "tables"
NAMES = ["SFEcogarch", "SFEmvol02", "SFEarch1qml", "SFEvolForecast", "SFEigarch", "SFEtimewn", "SFEtimegarch", "SFEtimeret", "SFEtail", "SFElshill",
         "SFElikarch1", "SFEkurgarch", "SFElikgarch", "SFEgarchest", "SFEvolgarchest", "SFEmvol01", "SFEmvol03", "SFEharRV"]
GERMAN = ["DAX", "ADIDAS", "AIRBUS", "ALLIANZ", "BASF", "BAYER", "BMW", "COMMERZBANK", "DEUTSCHE BANK", "DEUTSCHE BOERSE", "DEUTSCHE TELEKOM",
          "DHL GROUP", "EON", "HANNOVER RUECK", "INFINEON", "MERCEDES-BENZ", "MUENCHENER RUECK", "RHEINMETALL", "SAP", "SIEMENS", "VOLKSWAGEN"]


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


def write(name, rows):
    (TABLES / f"{name}.tex").write_text("\n".join(rows) + "\n")


def main():
    TABLES.mkdir(exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        r = dict(zip(NAMES, pool.map(run, NAMES)))
    tail, qml, est, ig, fc, bi = (r[k] for k in ("SFElshill", "SFEarch1qml", "SFEgarchest", "SFEigarch", "SFEvolForecast", "SFEmvol02"))
    vol, co, ret, sim, desc = (r[k] for k in ("SFEvolgarchest", "SFEcogarch", "SFEtimeret", "SFEmvol03", "SFEmvol01"))
    dax, ftse = "DAX", "FTSE 100"

    # ---- properties that the text states
    assert r["SFEtimegarch"]["kurt"] > 4 > 3.2 > r["SFEtimewn"]["kurt"]
    assert max(abs(ret[s]["kurt"]) for s in (dax, ftse)) < 20 and min(ret[s]["kurt"] for s in (dax, ftse)) > 16
    hill = np.array([[tail[s][side, 25] for side in ("upper", "lower")] for s in tail])  # series x tail x (LS, Hill)
    assert hill[..., 1].min() > 2 and hill[..., 0].min() < 2
    low = [s for s in tail if min(tail[s][side, 25][1] for side in ("upper", "lower")) - 1.645 * min(tail[s][side, 25][1] for side in ("upper", "lower")) / 5 < 2]
    assert all(abs(qml[n]["above"] - o) < .03 for n, o in ((100, .27), (250, .24), (500, .15), (1000, .10)))
    for s in (dax, ftse):
        g, t, e = (est[s, m] for m in ("GARCH", "TGARCH", "EGARCH"))
        assert e["loglik"] > t["loglik"] > g["loglik"] and e["bic"] < t["bic"] < g["bic"]
        assert t["par"]["alpham"] / t["se"]["alpham"] > 4 and e["par"]["theta"] / e["se"]["theta"] < -5
        assert abs(t["par"]["alpha"] / t["se"]["alpha"]) < 1 and all(abs(x["par"]["phi"] / x["se"]["phi"]) < 1.1 for x in (g, t, e))
        assert g["lb_raw"][1] < 1e-100 and g["zkurt"] > 4.8
        assert vol[s]["corr"] > .96 and vol[s]["mse"]["garch"] < vol[s]["mse"]["kernel"] < 1.02 * vol[s]["mse"]["garch"]
    assert est[dax, "GARCH"]["lb"][1] > .4 and .02 < est[ftse, "GARCH"]["lb"][1] < .03
    assert ig["cross"] == {"roll": None, "grow": None, "calm": None} and ig["break"]["share_above_99"] == 1
    for s in (dax, "S&P 500"):
        for h in (1, 5, 22):
            assert fc[s, h, "TGARCH"]["diff"] < 0 < min(fc[s, h, m]["diff"] for m in ("HIST", "EWMA", "HAR")) and fc[s, h, "HIST"]["dm"] > 2.9
        assert fc[s, 1, "TGARCH"]["dm"] < -3.9 and fc[s, 5, "TGARCH"]["dm"] < -2.9 and abs(fc[s, 22, "TGARCH"]["dm"]) < 1.96
    assert all(-1 < fc["S&P 500", h, "VIX"]["dm"] < 0 and fc["S&P 500", h, "VIX"]["bias"] > 1.2 for h in (1, 5, 22))
    assert max(bi["fits"]) - min(bi["fits"]) < .01 and bi["ll"]["BEKK"] > bi["ll"]["DCC"] > bi["ll"]["CCC"] and bi["bic"]["BEKK"] < bi["bic"]["DCC"] < bi["bic"]["CCC"]
    assert bi["cov_negative"] == 0 and bi["mindet"] > 0
    assert np.allclose(sim["parameters"], bi["q"], atol=1e-4) and np.allclose(sim["uni"], bi["uni"], atol=1e-4)
    c = co["check"]
    assert abs(c["simulated"] - c["formula"]) < 2 * c["se"] and abs(c["simulated"] - c["fifth"]) > 20 * c["se"]
    assert abs(2 * np.exp(np.euler_gamma) - 3.5621) < 1e-4

    hv = r["SFEharRV"]
    for x in ("RV", "r2"):
        assert hv[x, 1, "HAR-RV"]["dm"] < -4 and hv[x, 5, "HAR-RV"]["dm"] < -3 and abs(hv[x, 22, "HAR-RV"]["dm"]) < 1
        assert all(hv[x, h, "HAR-r2"]["diff"] > 0 for h in (1, 5, 22))
    assert abs(hv["RV", 1, "TGARCH"]["dm"]) < 1 and hv["RV", 22, "HAR-log"]["dm"] < -2.5 and abs(hv["r2", 22, "HAR-log"]["dm"]) < 1.96
    assert min((hv["RV", h, m]["qlike"], m) for m in ("GARCH", "TGARCH", "HAR-r2", "EWMA-RV", "HAR-RV", "HAR-log") for h in (1,))[1] == "HAR-log"
    assert abs(hv["RV", 5, "HAR-RV"]["diff2"]) < abs(hv["RV", 5, "HAR-RV"]["diff1"]) and abs(hv["RV", 1, "HAR-RV"]["diff2"]) < abs(hv["RV", 1, "HAR-RV"]["diff1"])

    # ---- tables
    for name, series in (("tail_german", GERMAN), ("tail_british", [ftse] + sorted(s for s in tail if s not in GERMAN and s != ftse))):
        assert len(series) == 21
        write(name, [f"{s} & " + " & ".join(number(x) for side in ("upper", "lower") for x in tail[s][side, 25]) + r" \\" + (r"\hline" if i == 0 else "")
                     for i, s in enumerate(series)])
    write("arch1qml", [f"{number(n, 0)} & {q['mean']:.3f} & {q['rmse']:.3f} & {100 * q['above']:.0f}\\% \\\\" for n, q in qml.items()])
    rows = []
    label = {"nu": r"\nu", "phi": r"\phi", "omega": r"\omega", "alpha": r"\alpha", "alpham": r"\alpha^{-}", "beta": r"\beta", "gamma": r"\gamma", "theta": r"\theta"}
    cols = [(s, m) for s in (dax, ftse) for m in ("GARCH", "TGARCH", "EGARCH")]
    for k, tex in label.items():
        rows.append(("$\\widehat{\\alpha}^{-}$ & " if k == "alpham" else f"$\\widehat{{{tex}}}$ & ") + " & ".join(number(est[c]["par"][k], 3) if k in est[c]["par"] else "" for c in cols) + r" \\")
        rows.append(" & " + " & ".join(f"({number(est[c]['par'][k] / est[c]['se'][k])})" if k in est[c]["par"] else "" for c in cols) + r" \\" + (r"\hline" if k == "phi" else ""))
    rows.append(r"\hline $\log L$ & " + " & ".join(number(est[c]["loglik"], 1) for c in cols) + r" \\")
    rows.append("BIC & " + " & ".join(number(est[c]["bic"], 1) for c in cols) + r" \\")
    write("garchest", rows)
    rows = []
    title = {"HIST": "historical, 250 days", "EWMA": "EWMA, $0.94$", "GARCH": "GARCH(1,1)", "TGARCH": "TGARCH(1,1)", "HAR": "HAR, daily returns", "VIX": "VIX, scaled"}
    for s in (dax, "S&P 500"):
        rows.append(r"\multicolumn{7}{l}{\textit{" + s.replace("&", r"\&") + r"}} \\")
        for m, name in title.items():
            if (s, 1, m) in fc:
                rows.append(f"{name} & " + " & ".join(f"{number(fc[s, h, m]['qlike'], 3)} & " + ("--" if m == "GARCH" else number(fc[s, h, m]["dm"])) for h in (1, 5, 22)) + r" \\")
        if s == dax:
            rows.append(r"\hline")
    write("forecast", rows)
    title = {"GARCH": "GARCH(1,1)", "TGARCH": "TGARCH(1,1)", "HAR-r2": "HAR, $r_t^2$", "EWMA-RV": "EWMA, $RV_t$", "HAR-RV": "HAR, $RV_t$", "HAR-log": r"HAR, $\log RV_t$"}
    write("har", [f"{name} & " + " & ".join(f"{number(hv['RV', h, m]['qlike'], 3)} & " + ("--" if m == "GARCH" else number(hv["RV", h, m]["dm"])) for h in (1, 5, 22)) + r" \\" + (r"\hline" if m == "HAR-r2" else "")
                  for m, name in title.items()])
    write("descriptive", [f"{s} & " + " & ".join(number(100 * desc[s][k], d) for k, d in (("min", 2), ("max", 2), ("mean", 3), ("median", 3), ("sd", 2), ("se", 3))) + r" \\" for s in (dax, ftse)])
    write("bivariate", [f"{m} & {k} & {number(bi['ll'][m], 1)} & {number(bi['bic'][m], 1)} \\\\" for m, k in (("CCC", 7), ("DCC", 9), ("BEKK", 11))])
    rows = [f"${t}$ & {v:.2f} & " + " & ".join(f"{co[k]['median'][j]:.3f} & ({co[k]['q1'][j]:.3f}, {co[k]['q3'][j]:.3f})" for k in ("actual", "unit", "fine")) + r" \\"
            for j, (t, v) in enumerate(((r"\beta", .08), (r"\eta", .10), (r"\varphi", .06)))]
    write("cogarch", rows)

    # ---- values in the text
    G, T, E, M = ({s: est[s, m] for s in (dax, ftse)} for m in ("GARCH", "TGARCH", "EGARCH", "GARCH-M"))
    ts = lambda x, k: x["par"][k] / x["se"][k]
    per = lambda x: x["par"]["alpha"] + x["par"]["beta"]
    half = lambda p: np.log(.5) / np.log(p)
    var = lambda x: x["par"]["omega"] / (1 - per(x))
    q, se = bi["q"], bi["se"]
    raw = lambda x, d: f"{x:.{d}f}"
    w, a, b, _ = ig["full"]
    v = {"Ndax": number(ret[dax]["n"], 0), "Nftse": number(ret[ftse]["n"], 0), "KurtDax": number(ret[dax]["kurt"], 1), "KurtFtse": number(ret[ftse]["kurt"], 1),
         "MinDax": number(100 * ret[dax]["min"][1], 1), "MinFtse": number(100 * ret[ftse]["min"][1], 1), "KurtWn": number(r["SFEtimewn"]["kurt"], 1),
         "KurtSim": number(r["SFEtimegarch"]["kurt"], 1),
         "TailDaxUp": number(tail[dax]["upper", 25][1]), "TailDaxLow": number(tail[dax]["lower", 25][1]), "TailFtseUp": number(tail[ftse]["upper", 25][1]),
         "TailFtseLow": number(tail[ftse]["lower", 25][1]), "SlopeDaxUp": number(r["SFEtail"][dax, "returns"]), "SlopeDaxLow": number(r["SFEtail"][dax, "losses"]),
         "SlopeFtseUp": number(r["SFEtail"][ftse, "returns"]), "SlopeFtseLow": number(r["SFEtail"][ftse, "losses"]),
         "TailSeLs": number(tail[dax]["lower", 25][0] * (2 / 25) ** .5), "TailSeHill": number(tail[dax]["lower", 25][1] / 5),
         "TailMin": number(hill[..., 1].min()), "TailMax": number(hill[..., 1].max()), "TailBelowFour": str(int(np.sum(hill[..., 1] < 4))),
         "TailDaxTen": number(tail[dax]["lower", 10][1]), "TailDaxFifty": number(tail[dax]["lower", 50][1]), "TailBelowThree": str(int(np.sum(hill[..., 1] < 3))),
         "TailNotTwo": str(len(low)),
         "LikMin": number(r["SFElikarch1"][100]["min"]), "LikMax": number(r["SFElikarch1"][100]["max"]), "LikMinBig": number(r["SFElikarch1"][1000]["min"]),
         "LikMaxBig": number(r["SFElikarch1"][1000]["max"]),
         "QmlFive": number(100 * qml[500]["above"], 0), "QmlThousand": number(100 * qml[1000]["above"], 0),
         "SurfA": number(r["SFElikgarch"]["alpha"]), "SurfB": number(r["SFElikgarch"]["beta"]), "SurfLow": number(r["SFElikgarch"]["low"]), "SurfHigh": number(r["SFElikgarch"]["high"]),
         "PerDax": number(per(G[dax]), 3), "PerFtse": number(per(G[ftse]), 3), "HalfDax": number(half(per(G[dax])), 0), "HalfFtse": number(half(per(G[ftse])), 0),
         "SdDax": number(var(G[dax]) ** .5), "SdFtse": number(var(G[ftse]) ** .5),
         "TminusDax": number(ts(T[dax], "alpham")), "TminusFtse": number(ts(T[ftse], "alpham")), "TthetaDax": number(ts(E[dax], "theta")), "TthetaFtse": number(ts(E[ftse], "theta")),
         "LogGapDax": number(T[dax]["loglik"] - G[dax]["loglik"], 1), "LogGapFtse": number(T[ftse]["loglik"] - G[ftse]["loglik"], 1),
         "LbDax": number(G[dax]["lb"][0], 1), "LbDaxP": number(G[dax]["lb"][1]), "LbFtse": number(G[ftse]["lb"][0], 1), "LbFtseP": number(G[ftse]["lb"][1]),
         "LbRawDax": number(G[dax]["lb_raw"][0], 0), "LbRawFtse": number(G[ftse]["lb_raw"][0], 0),
         "ZkurtDax": number(G[dax]["zkurt"], 1), "ZkurtFtse": number(G[ftse]["zkurt"], 1),
         "KestenDax": number(G[dax]["tail"], 1), "KestenFtse": number(G[ftse]["tail"], 1), "KestenDaxNormal": number(G[dax]["tail_normal"], 1), "KestenFtseNormal": number(G[ftse]["tail_normal"], 1),
         "LamDax": number(M[dax]["par"]["lambda"], 3), "LamDaxT": number(ts(M[dax], "lambda")), "LamFtse": number(M[ftse]["par"]["lambda"], 3), "LamFtseT": number(ts(M[ftse], "lambda")),
         "NewsDown": number(est[dax, "news"]["TGARCH"][0]), "NewsUp": number(est[dax, "news"]["TGARCH"][1]), "NewsGarch": number(est[dax, "news"]["GARCH"][0]),
         "NewsEDown": number(est[dax, "news"]["EGARCH"][0]), "NewsEUp": number(est[dax, "news"]["EGARCH"][1]),
         "Nlong": number(ig["n"], 0), "LongW": raw(w, 4), "LongA": raw(a, 4), "LongB": raw(b, 4), "LongPer": raw(a + b, 4), "LongSd": number(ig["full_sd"]), "LongSample": number(ig["sample_sd"]),
         "PerMin": number(ig["range"][0], 3), "PerMax": number(ig["range"][2], 3), "RatioMin": number(ig["sd_ratio"][0]), "RatioMax": number(ig["sd_ratio"][1]),
         "ContainsOne": number(100 * ig["contains_one"], 0), "Windows": str(ig["origins"]), "ForecastsLong": number(ig["forecasts"], 0),
         "MseOne": number(ig["ratio"]["roll"][1]), "MseTwenty": number(ig["ratio"]["roll"][20]), "MseYear": number(ig["ratio"]["roll"][250]), "MseYearGrow": number(ig["ratio"]["grow"][250]),
         "MseTwentyCalm": number(ig["ratio"]["calm"][20]), "MseYearCalm": number(ig["ratio"]["calm"][250]), "BreakMedian": number(ig["break"]["median_break"], 3),
         "VolWD": raw(vol[dax]["omega"], 4), "VolAD": raw(vol[dax]["alpha"], 4), "VolBD": raw(vol[dax]["beta"], 4), "VolWF": raw(vol[ftse]["omega"], 4), "VolAF": raw(vol[ftse]["alpha"], 4),
         "VolBF": raw(vol[ftse]["beta"], 4), "BandDax": str(vol[dax]["h"]), "BandFtse": str(vol[ftse]["h"]), "CorrDax": number(vol[dax]["corr"]), "CorrFtse": number(vol[ftse]["corr"]),
         "PeakDax": number(vol[dax]["peak"][1], 1), "PeakFtse": number(vol[ftse]["peak"][1], 1), "MseKernelDax": number(100 * (vol[dax]["mse"]["kernel"] / vol[dax]["mse"]["garch"] - 1), 1),
         "MseKernelFtse": number(100 * (vol[ftse]["mse"]["kernel"] / vol[ftse]["mse"]["garch"] - 1), 1), "MseTwoDax": number(100 * (1 - vol[dax]["mse"]["two"] / vol[dax]["mse"]["garch"]), 0),
         "FcDax": number(fc[dax, 1, "GARCH"]["n"], 0), "FcSp": number(fc["S&P 500", 1, "GARCH"]["n"], 0), "VixBias": number(100 * (fc["S&P 500", 1, "VIX"]["bias"] - 1), 0),
         "HarN": number(hv["info"]["n"], 0), "HarFc": number(hv["RV", 1, "GARCH"]["n"], 0), "HarLevel": number(100 * (hv["info"]["level"] - 1), 0), "HarVol": number(hv["info"]["vol"], 0),
         "HarAcfRv": number(hv["info"]["acf_rv_raw"]), "HarAcfSq": number(hv["info"]["acf_r2"]), "HarGapDays": str(hv["info"]["incomplete"]),
         "HarSqOne": number(hv["r2", 1, "HAR-RV"]["dm"]), "HarSqFive": number(hv["r2", 5, "HAR-RV"]["dm"]),
         "HarFirst": number(-hv["RV", 1, "HAR-RV"]["diff1"], 3), "HarSecond": number(-hv["RV", 1, "HAR-RV"]["diff2"], 3),
         "Nbi": number(bi["n"], 0), "CorrBi": number(desc["corr"]), "CzeroA": raw(q[0], 3), "CzeroB": raw(q[1], 3), "CzeroC": raw(q[2], 3),
         "Aaa": raw(q[3], 3), "Aba": raw(q[4], 3), "Aab": raw(q[5], 3), "Abb": raw(q[6], 3), "Baa": raw(q[7], 3), "Bba": raw(q[8], 3), "Bab": raw(q[9], 3), "Bbb": raw(q[10], 3),
         "TAba": number(q[4] / se[4]), "TAab": number(q[5] / se[5]), "TBba": number(q[8] / se[8]), "TBab": number(q[9] / se[9]), "BekkLog": f"{bi['ll']['BEKK']:,.1f}".replace(",", r"\,"), "PerBekk": number(bi["persistence"], 3),
         "RhoCcc": number(bi["ccc"]), "DccG": number(bi["dcc"][0], 3), "DccD": number(bi["dcc"][1], 3), "RhoMin": number(bi["rho_dcc"][0]), "RhoMax": number(bi["rho_dcc"][2]),
         "PeakBi": number(bi["peak"][1], 1), "RankBekk": number(sim["corr_bekk"]), "RankUni": number(sim["corr_uni"]),
         "CogSim": number(c["simulated"]), "CogSe": number(c["se"]), "CogFormula": number(float(c["formula"]))}
    lines = ["% Generated by QuantLets/Ch13/reproduce.py. Do not edit by hand."] + [f"\\newcommand{{\\ChThirteen{k}}}{{{x}}}" for k, x in v.items()]
    (ROOT / "chapter_values.tex").write_text("\n".join(lines) + "\n")
    print("lower confidence bound below 2:", low)
    print({k: (str(x["min"][0]), str(x["max"][0])) for k, x in ret.items()}, bi["rho_dcc"], ig["range"], ig["first"])
    return v


if __name__ == "__main__":
    for k, x in main().items():
        print(f"ChThirteen{k} = {x}")
