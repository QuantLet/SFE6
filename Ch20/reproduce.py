"""Regenerate the figures, table bodies and numbers of Chapter 20 and check the properties that the text states.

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
NAMES = ["SFEVolaPCA", "SFEVolaCov", "SFEVolaTermStructure", "SFEPCA", "SFEvolaStability", "SFEstraddleRisk", "SFEmaxLoss", "SFEvolaBacktest", "SFEvolsurfKernel"]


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
    first = run(NAMES[0])                                       # downloads the VSTOXX file if it is missing
    with ThreadPoolExecutor(4) as pool:
        r = {NAMES[0]: first, **dict(zip(NAMES[1:], pool.map(run, NAMES[1:])))}
    pc, cv, ts, ld, sb, st, ml, bt, vs = (r[k] for k in NAMES)
    P, M = ("parallel", "calendar", "butterfly"), ("VaR, 2", "VaR, 5", "EWMA, 5", "historical", "filtered", "ML, 2")

    # ---- properties that the text states
    assert abs(pc["VDAX, daily"]["share"][:3] - [70.05, 13.07, 5.57]).max() < .01 and pc["VIX, daily"]["cum"][1] > 99
    assert cv["VDAX"]["adf_p_min"] > .1 and cv["VDAX"]["kpss_p_max"] < .05 and cv["VDAX"]["diff_p_max"] < .01 and cv["VIX"]["adf_p_max"] < .01 and cv["roll"]["sub1"] > 2 * cv["roll"]["constant"]
    assert ts["negative_forward"] == 0 and round(ld["S&P 500"]["decay"], 2) == -.52 and vs["DAX"]["failed"] == 0
    assert (sb["VDAX"]["z"] > 1.96).all() and (sb["VDAX, logs"]["z"][2] < 1.96).all() and (sb["VIX, logs"]["z"][2] < 1.96).all() and (sb["VIX"]["z"][2] < 1.96).all() and (sb["VIX"]["z"][1] > 1.96).all()
    assert st["equal"]["gamma_1pct"] > .05 and abs(st["gamma"]["gamma_1pct"]) < 1e-9 and st["gamma"]["up"] < 30 and st["gamma"]["vega"] > 90 and st["equal"]["vega"] < 80 and st["big"]["share_above_need"] < 1
    assert ml["butterfly"]["share"][1] < 60 and ml["calendar"]["share"][1] < 91 and ml["parallel"]["share"][1] > 99
    assert all(bt[f"{p}, short", m]["p"] < .001 for p in P for m in ("VaR, 2", "VaR, 5", "EWMA, 5")) and all(bt[f"{p}, short", "ML, 2"]["N"] > bt["expected"] for p in P)
    assert bt["butterfly, long", "VaR, 2"]["N"] > 4 * bt["expected"] and bt["butterfly, long", "VaR, 5"]["p"] > .5 and all(bt[f"{p}, {s}", "filtered"]["N"] < 1.6 * bt["expected"] for p in P for s in ("long", "short"))

    # ---- tables
    C = cv["cov"]
    write("cov", [f"Sub {i + 1} & " + " & ".join((r"{\bf %s}" if i == j else "%s") % number(C[i, j]) for j in range(8)) + r" \\" for i in range(8)])
    D = ("VDAX, daily", "VSTOXX, daily", "VIX, daily")
    write("variance", [f"{k + 1} & " + " & ".join(f"{number(pc[d]['share'][k])} & {number(pc[d]['cum'][k])}" if k < len(pc[d]["cum"]) else "&" for d in D) + r" \\" for k in range(8)])
    line = lambda lab, c: f"{lab} & " + " & ".join([number(v) for v in c] + [""] * (8 - len(c))) + r" \\"
    rows = []
    for name, lab in (("VDAX", "VDAX, 18.03.96--19.12.97"), ("VIX", "S\\&P 500, 04.01.11--30.11.26")):
        w = [pc[f"{name}, weekly {k}"]["cum"] for k in range(1, 6)]
        w.sort(key=lambda c: c[0])
        rows += [r"\multicolumn{9}{l}{\bf " + lab + r"} \\", line("daily data", pc[f"{name}, daily"]["cum"]), line("weekly data, lowest", w[0]), line("weekly data, highest", w[-1]), line("sub-period 1", pc[f"{name}, half 1"]["cum"]), line("sub-period 2", pc[f"{name}, half 2"]["cum"])]
        rows[-1] += r"\hline" if name == "VDAX" else ""
    write("periods", rows)
    lab = {"VDAX": "VDAX, levels", "VDAX, logs": "VDAX, logs", "VIX": r"S\&P 500, levels", "VIX, logs": r"S\&P 500, logs"}
    write("stability", [f"{lab[d] if k == 0 else ''} & {k + 1} & {number(sb[d]['diff'][k])} & " + " & ".join(number(sb[d]["z"][i, k], 1) for i in range(3)) + (f" & {number(sb[d]['angle1'], 0)} & {number(sb[d]['angle'], 0)}" if k == 0 else " & &") + r" \\" for d in lab for k in range(2)])
    lab = {"equal": "one against one", "gamma": "gamma-neutral"}
    write("straddle", [f"{lab[p]} & {number(st[p]['sd'])} & {number(st[p]['worst'])} & {number(st[p]['gamma_1pct'], 3)} & {number(st[p]['vega_point'])} & {number(st[p]['vega'], 1)} & {number(st[p]['delta, gamma, theta, rho'], 1)} & {number(st[p]['vanna, volga'], 1)}" + r" \\" for p in lab])
    vega = {"parallel": "$(1,1,1,1)$", "calendar": "$(1,0,0,-1)$", "butterfly": "$(1,-2,1,0)$"}
    write("maxloss", [f"{p} & {vega[p]} & " + " & ".join(number(ml[p]["share"][k - 1], 1) for k in (1, 2, 3)) + " & " + " & ".join(number(ml[p][q][k - 1]) for q in ("var", "ml") for k in (2, 5)) + r" \\" for p in P])
    star = lambda o: f"{o['N']}" + ("$^\\ast$" if o["p"] < .05 else "")
    write("backtest", [f"{p}, {s} & " + " & ".join(star(bt[f"{p}, {s}", m]) for m in M) + r" \\" + (r"\hline" if s == "short" and p != "butterfly" else "") for p in P for s in ("long", "short")])

    # ---- values in the text
    z, fa = sb["VDAX"], ml["factor"]
    v = {"N": number(pc["n_vix"], 0), "VstoxxN": number(pc["n_vstoxx"], 0), "Inv": number(ts["inverted"], 0), "Max": number(ts["vix_max"], 1), "MaxYear": number(ts["y1_that_day"], 1),
         "MeanS": number(ts["means"][0], 1), "MeanL": number(ts["means"][4], 1), "RollC": number(cv["roll"]["constant"], 1), "RollS": number(cv["roll"]["sub1"], 1),
         "AdfOld": number(cv["VDAX"]["adf_p_min"]), "AdfNew": pvalue(cv["VIX"]["adf_p_max"]), "Decay": number(ld["S&P 500"]["decay"]),
         "VTwo": number(pc["VIX, daily"]["cum"][1], 1), "VOne": number(pc["VIX, daily"]["cum"][0], 1), "WkLo": number(min(pc[f"VDAX, weekly {k}"]["cum"][0] for k in range(1, 6)), 0), "WkHi": number(max(pc[f"VDAX, weekly {k}"]["cum"][0] for k in range(1, 6)), 0),
         "DiffOne": number(z["diff"][0]), "DiffTwo": number(z["diff"][1]), "DiffLogOne": number(sb["VDAX, logs"]["diff"][0]), "DiffLogTwo": number(sb["VDAX, logs"]["diff"][1]),
         "Angle": number(z["angle"], 0), "AngleOne": number(z["angle1"], 0), "AngleV": number(sb["VIX, logs"]["angle"], 0),
         "KuOne": number(sb["roll"]["kurtosis"][0], 1), "KuTwo": number(sb["roll"]["kurtosis"][1], 1), "RollLo": number(sb["roll"]["share2"][0], 0), "RollSdLo": number(sb["roll"]["sd"][0], 0), "RollSdHi": number(sb["roll"]["sd"][1], 0), "RollAngle": number(sb["roll"]["angle_max"], 0),
         "StRatio": number(st["ratio"], 1), "StUp": number(st["gamma"]["up"], 0), "StUpEq": number(st["equal"]["up"], 0), "StBeta": number(st["beta"], 1), "StNeed": number(st["need"], 1), "StBig": str(st["big"]["n"]), "StBigRatio": number(st["big"]["median_ratio"], 1),
         "StVega": number(st["equal"]["vega"], 0), "StVegaG": number(st["gamma"]["vega"], 0), "StFull": number(st["equal"]["delta, gamma, theta, rho"], 0),
         "AddBoth": number(ml["additive"]["both"]), "AddSum": number(ml["additive"]["sum"]), "FacOne": number(fa[1]), "FacTwo": number(fa[2]), "FacFive": number(fa[5]), "FacEight": number(fa[8]), "Outside": number(ml["outside"], 1),
         "MlBut": number(ml["butterfly"]["share"][1], 0), "MlCal": number(ml["calendar"]["share"][1], 0),
         "BtN": number(bt["n"], 0), "BtExp": number(bt["expected"], 0), "BtButL": str(bt["butterfly, long", "VaR, 2"]["N"]), "BtButS": str(bt["butterfly, short", "VaR, 2"]["N"]), "BtButFive": str(bt["butterfly, long", "VaR, 5"]["N"]),
         "BtMlP": str(bt["parallel, short", "ML, 2"]["N"]), "BtMlC": str(bt["calendar, short", "ML, 2"]["N"]), "BtMlB": str(bt["butterfly, short", "ML, 2"]["N"]),
         "BtFl": str(min(bt[f"{p}, {s}", "filtered"]["N"] for p in P for s in ("long", "short"))), "BtFh": str(max(bt[f"{p}, {s}", "filtered"]["N"] for p in P for s in ("long", "short"))),
         "BtHl": str(min(bt[f"{p}, {s}", "historical"]["N"] for p in P for s in ("long", "short"))), "BtHh": str(max(bt[f"{p}, {s}", "historical"]["N"] for p in P for s in ("long", "short"))), "BtEx": number(bt["parallel, short", "VaR, 2"]["excess"], 1),
         "SfDaxN": str(vs["DAX"]["n"]), "SfBtcN": str(vs["bitcoin"]["n"])}
    lines = ["% Generated by QuantLets/Ch20/reproduce.py. Do not edit by hand."] + [f"\\newcommand{{\\ChTwenty{k}}}{{{x}}}" for k, x in v.items()]
    (ROOT / "chapter_values.tex").write_text("\n".join(lines) + "\n")
    return v


if __name__ == "__main__":
    for k, x in main().items():
        print(f"ChTwenty{k} = {x}")
