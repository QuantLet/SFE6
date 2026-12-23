"""Regenerate Chapter 11 from its independently runnable Quantlets.

Writes chapter_values.tex (macros \\ChEleven...) and the table bodies tables/*.tex that sfe_11.tex inputs.
"""
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "tables"
GERMAN_N, BRITISH_N = 21, 21
SHORT = {"DEUTSCHE TELEKOM": "DEUTSCHE TEL.", "MUENCHENER RUECK": "MUENCH. RUECK", "DEUTSCHE BOERSE": "DEUTSCHE BOERSE",
         "BRIT. AMER. TOBACCO": "BRIT. AM. TOB.", "LONDON STOCK EXCH.": "LSE GROUP", "GLAXOSMITHKLINE": "GSK",
         "HANNOVER RUECK": "HANNOVER RUECK", "COMPASS GROUP": "COMPASS GR.", "LLOYDS BANKING": "LLOYDS BANK."}
DISPLAY = {"BMW": "BMW", "SAP": "SAP", "EON": "E.ON", "DHL GROUP": "DHL Group", "MERCEDES-BENZ": "Mercedes-Benz",
           "MUENCHENER RUECK": "M\\\"unchener R\\\"uck", "HANNOVER RUECK": "Hannover R\\\"uck",
           "DEUTSCHE BOERSE": "Deutsche B\\\"orse", "ASTRAZENECA": "AstraZeneca", "BP": "BP", "HSBC": "HSBC",
           "BAE SYSTEMS": "BAE Systems", "RELX": "RELX", "GLAXOSMITHKLINE": "GlaxoSmithKline"}


def load_quantlet(name):
    return runpy.run_path(str(ROOT / name / (name + ".py")))


def number(value, digits=2):
    s = f"{value:,.{digits}f}".replace(",", r"\,")
    return s.replace("-", "$-$") if s.startswith("-") else s


def tex_name(name):
    return name.replace("&", r"\&")


def returns_table(names, stats):
    lines = []
    for i, name in enumerate(names):
        s = stats[name]
        lines.append(f"{tex_name(name)} & {number(s['rho_r'], 4)} & {number(s['rho_r2'], 4)} & {number(s['rho_abs'], 4)}"
                     f" & {number(s['skew'])} & {number(s['kurt'])} & {number(s['bj'], 1)} \\\\")
        if i == 0:
            lines.append(r"\hline")
    return "\n".join(lines) + "\n"


def unit_root_table(names, res):
    keys = ["adf_c_0", "adf_c_4", "adf_ct_0", "adf_ct_4"]
    lines = []
    for i, name in enumerate(names):
        r = res[name]
        lags = r["lags"]
        cells = [r[k] for k in keys] + [r[f"kpss_c_{lags[0]}"], r[f"kpss_c_{lags[1]}"],
                                        r[f"kpss_ct_{lags[0]}"], r[f"kpss_ct_{lags[1]}"]]
        lines.append(tex_name(SHORT.get(name, name)) + " & " + " & ".join(number(v) + ("$^*$" if rej else "") for v, rej, _ in cells) + r" \\")
        if i == 0:
            lines.append(r"\hline")
    return "\n".join(lines) + "\n"


def main():
    TABLES.mkdir(exist_ok=True)
    ret = load_quantlet("SFEReturns")["main"]()
    unit = load_quantlet("SFEAdfKpss")["main"]()
    sim = load_quantlet("SFEadfSimu")["main"]()
    cir = load_quantlet("SFEcir")["main"]()
    vr = load_quantlet("SFEvarianceRatio")["main"]()
    wn = load_quantlet("SFEtimewr")["main"]()
    ar = load_quantlet("SFEacfar1")["main"]()

    names, st = ret["names"], ret["stats"]
    stocks = [n for n in names if n not in ("DAX", "FTSE 100")]
    band = 1.96 / st["DAX"]["n"] ** .5
    # stylised facts that the text states
    assert len(stocks) == 40 and all(abs(st[n]["rho_r"]) < .1 for n in names)
    assert all(st[n]["rho_abs"] > 1.96 / st[n]["n"] ** .5 for n in names)
    assert all(st[n]["kurt"] > 5 for n in names) and min(st[n]["bj"] for n in names) > 9.21
    assert st["DAX"]["acf_abs_50"] > band and st["DAX"]["abs_above_band"] > 50
    # unit roots: log prices integrated in most cases, KPSS rejects nearly always
    ures = unit["res"]
    assert unit["names"] == names and all(ures[n]["lags"] == (8, 26) for n in names)
    adf_c0 = [n for n in names if ures[n]["adf_c_0"][1]]
    adf_ct0 = [n for n in names if ures[n]["adf_ct_0"][1]]
    kpss_keys = [k for k in ures["DAX"] if k.startswith("kpss")]
    kpss_rej = sum(ures[n][k][1] for n in names for k in kpss_keys)
    assert len(adf_c0) < 10 and len(adf_ct0) < 10 and kpss_rej >= 160
    # Monte Carlo: size distortion for beta = -0.9 shrinks with p, power falls with p
    t = sim["table"]
    assert t[(1., 3, -.9)] > t[(1., 11, -.9)] > .05 and t[(.9, 3, 0.)] > t[(.9, 11, 0.)]
    assert abs(t[(1., 3, 0.)] - .05) < .015 and abs(t[(1., 11, 0.)] - .05) < .015
    assert cir["shape"][.2]["max_tau"] < .1 and cir["shape"][.01]["max_tau"] > 49 and 0 < cir["hump_peak"] < 10
    v3 = vr["res"]
    assert all(abs(v3[n][q][2]) < 1.96 for n in ("DAX", "FTSE 100") for q in v3[n])
    assert abs(v3["DOW JONES"][2][1]) > 1.96 and abs(v3["DOW JONES"][5][2]) < 1.96

    (TABLES / "returns_german.tex").write_text(returns_table(names[:GERMAN_N], st))
    (TABLES / "returns_british.tex").write_text(returns_table(names[GERMAN_N:], st))
    (TABLES / "unitroot_german.tex").write_text(unit_root_table(names[:GERMAN_N], ures))
    (TABLES / "unitroot_british.tex").write_text(unit_root_table(names[GERMAN_N:], ures))
    rows = []
    for alpha in (1., .9):
        for j, p in enumerate((3, 11)):
            lead = (f"{alpha:g}" if j == 0 else "")
            rows.append(f"{lead} & {p} & " + " & ".join(f"{t[(alpha, p, b)]:.3f}" for b in (-.99, -.9, 0., .9)) + r" \\")
        if alpha == 1.:
            rows.append(r"\hline")
    (TABLES / "adfsimu.tex").write_text("\n".join(rows) + "\n")
    rows = []
    for k, n in enumerate(vr["names"]):
        for q in (2, 5, 10, 20):
            vq, z, zs = v3[n][q]
            rows.append((tex_name(n) if q == 2 else "") + f" & {q} & {number(vq, 3)} & {number(z)} & {number(zs)} \\\\")
        if k < len(vr["names"]) - 1:
            rows.append(r"\hline")
    (TABLES / "varianceratio.tex").write_text("\n".join(rows) + "\n")

    by = lambda key: sorted(stocks, key=lambda n: st[n][key])
    r2_insig = [n for n in names if st[n]["rho_r2"] <= 1.96 / st[n]["n"] ** .5]
    title = lambda n: DISPLAY.get(n, n.title())
    v = {"Nobs": number(st["DAX"]["n"], 0), "NobsUK": number(st["FTSE 100"]["n"], 0), "Band": number(band, 3),
         "RhoMaxName": title(by("rho_r")[-1]), "RhoMax": number(st[by("rho_r")[-1]]["rho_r"], 4),
         "RhoMinName": title(by("rho_r")[0]), "RhoMin": number(st[by("rho_r")[0]]["rho_r"], 4),
         "KurtMinName": title(by("kurt")[0]), "KurtMin": number(st[by("kurt")[0]]["kurt"]),
         "KurtMaxName": title(by("kurt")[-1]), "KurtMax": number(st[by("kurt")[-1]]["kurt"]),
         "SquaredInsig": str(len(r2_insig)), "SquaredInsigNames": ", ".join(title(n) for n in r2_insig),
         "SkewNeg": str(sum(st[n]["skew"] < 0 for n in names)),
         "KpssAccept": "; ".join(f"{title(n)}, {'with' if 'ct' in k else 'without'} trend, $T={k.split('_')[-1]}$" for n in names for k in kpss_keys if not ures[n][k][1]),
         "DaxKurt": number(st["DAX"]["kurt"]), "FtseKurt": number(st["FTSE 100"]["kurt"]),
         "DaxSkew": number(st["DAX"]["skew"]), "BjMin": number(min(st[n]["bj"] for n in names), 1),
         "DaxAbsFifty": number(st["DAX"]["acf_abs_50"], 3), "DaxAbsAbove": str(st["DAX"]["abs_above_band"]),
         "FtseAbsAbove": str(st["FTSE 100"]["abs_above_band"]),
         "AdfRejC": str(len(adf_c0)), "AdfRejCt": str(len(adf_ct0)),
         "AdfRejCNames": ", ".join(title(n) for n in adf_c0), "AdfRejCtNames": ", ".join(title(n) for n in adf_ct0),
         "AdfCritC": number(ures["DAX"]["adf_c_0"][2]), "AdfCritCt": number(ures["DAX"]["adf_ct_0"][2]),
         "KpssLagShort": str(ures["DAX"]["lags"][0]), "KpssLagLong": str(ures["DAX"]["lags"][1]),
         "KpssRej": str(kpss_rej), "KpssAll": str(len(names) * len(kpss_keys)),
         "SimR": number(sim["R"], 0), "SimN": str(sim["n"]),
         "SimSizeThree": number(t[(1., 3, -.9)], 3), "SimSizeEleven": number(t[(1., 11, -.9)], 3),
         "SimPowThree": number(t[(.9, 3, 0.)], 3), "SimPowEleven": number(t[(.9, 11, 0.)], 3),
         "CirLimit": number(100 * cir["limit"]), "CirHumpPeak": number(cir["hump_peak"], 1),
         "CirHumpMax": number(100 * cir["hump_max"]),
         "VrDowZ": number(v3["DOW JONES"][2][1]), "VrDowZs": number(v3["DOW JONES"][2][2]),
         "VrDowVq": number(v3["DOW JONES"][2][0], 3),
         "WnInside": number(100 * wn["acf_inside"], 0), "ArRhoHalf": number(ar["rho1_hat"][.5], 3),
         "ArRhoNinetyNine": number(ar["rho1_hat"][.99], 3)}
    lines = ["% Generated by QuantLets/Ch11/reproduce.py. Do not edit by hand."]
    lines += [f"\\newcommand{{\\ChEleven{k}}}{{{x}}}" for k, x in v.items()]
    (ROOT / "chapter_values.tex").write_text("\n".join(lines) + "\n")
    return v


if __name__ == "__main__":
    for k, x in main().items():
        print(f"ChEleven{k} = {x}")
