"""Regenerate Chapter 6 from its independently runnable Quantlets and write chapter_values.tex."""
import datetime as dt
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIGURES = ("SFEbsprices", "SFErangen1", "SFErangen2", "SFErandu", "SFEfibonacci", "SFEbmuller",
           "SFEdelta", "SFEtheta", "SFEgamma", "SFEvega", "SFEvolga", "SFEvanna")


def load_quantlet(name):
    return runpy.run_path(str(ROOT / name / (name + ".py")))


def number(value, digits=2):
    # Thin spaces group thousands, as elsewhere in the book.
    return f"{value:,.{digits}f}".replace(",", r"\,")


def date(iso):
    d = dt.date.fromisoformat(iso)
    return f"{d.day} {d:%B %Y}"


def main():
    figs = {name: load_quantlet(name)["main"]() for name in FIGURES}
    bsbm = load_quantlet("SFEbsbm")["main"]()
    approx = load_quantlet("SFENormalApprox")["main"]()
    opt1 = load_quantlet("SFEBSCopt1")["main"]()
    opt2 = load_quantlet("SFEBSCopt2")["main"]()
    hedge = load_quantlet("SFEhedgeSim")["main"]()
    week = load_quantlet("SFEweekendVol")["main"]()
    hv = load_quantlet("SFEhistImpliedVol")["main"]()
    smile = load_quantlet("SFEVolSurfPlot")["main"]()
    rv = load_quantlet("SFErealizedVol")["main"]()

    # The Amazon call of Chapter 1 has the same Black-Scholes premium here.
    assert abs(bsbm["C0"] - 23.62) < .005
    # Approximations a), b) and c) have the error bounds quoted in the text.
    assert approx["max_err"]["a"] < 1.2e-5 and approx["max_err"]["b"] < 7.5e-8 and approx["max_err"]["c"] < 8.4e-6
    # The lattice structure of the generators.
    assert figs["SFErangen1"]["lines"] == [-1, 0] and figs["SFErangen2"]["lines"] == [0, 1, 2, 3, 4]
    assert figs["SFErandu"]["planes"] == 15
    # Delta hedging: the mean cost is the Black-Scholes price and the risk falls with the rebalancing interval.
    delta = [r for r in hedge["rows"] if r[0] == "delta"]
    stop = [r for r in hedge["rows"] if r[0] == "stop-loss"]
    assert abs(delta[-1][2] - hedge["price"]) < .05 and all(a[4] > b[4] for a, b in zip(delta, delta[1:]))
    # Weekend variance is far below three one-day variances.
    assert week["spx_var_ratio"] < 2

    values = {
        "BsAtm": number(figs["SFEbsprices"]["atm_half"]), "BsAtmHigh": number(figs["SFEbsprices"]["atm_half_high"]),
        "AmznK": number(bsbm["K"], 0), "AmznCzero": number(bsbm["C0"]), "AmznVol": number(100 * bsbm["sigma"], 2),
        "AmznPeak": number(bsbm["peak"]), "AmznPeakDate": date(bsbm["peak_date"]), "AmznPeakS": number(bsbm["peak_S"]),
        "AmznEnd": number(bsbm["ST"]),
        "OptA": number(opt1["norm_a"], 5), "OptB": number(opt1["norm_b"], 5), "OptC": number(opt1["norm_c"], 5),
        "OptD": number(opt1["norm_d"], 5), "OptExact": number(opt1["exact"], 5),
        "BankCall": number(opt2["total"], 0), "BankPerShare": number(opt2["per_share"], 4),
        "HedgePrice": number(hedge["price"], 2), "HedgeM": number(hedge["M"], 0),
        "DeltaMeanCost": number(delta[-1][2], 2),
        "SpxNOne": number(week["spx_n_one"], 0), "SpxNMon": number(week["spx_n_mon"], 0),
        "SpxSdOne": number(100 * week["spx_sd_one"], 2), "SpxSdMon": number(100 * week["spx_sd_mon"], 2),
        "SpxVarRatio": number(week["spx_var_ratio"], 2), "SpxSdRatio": number(week["spx_sd_ratio"], 2),
        "BtcSdWeek": number(100 * week["btc_sd_week"], 2), "BtcSdEnd": number(100 * week["btc_sd_end"], 2),
        "BtcSdRatio": number(week["btc_sd_ratio"], 2),
        "VixMeanIv": number(hv["mean_iv"], 1), "VixMeanHv": number(hv["mean_hv"], 1),
        "VixShare": number(100 * hv["share_iv_above_fwd"], 0), "VixPremium": number(hv["mean_premium"], 1),
        "VixCorrIv": number(hv["corr_iv_fwd"], 2), "VixCorrHv": number(hv["corr_hv_fwd"], 2),
        "VixLastIv": number(hv["last_iv"], 1), "VixLastHv": number(hv["last_hv"], 1),
        "HvMax": number(hv["hv_max"], 1), "HvMaxDate": date(hv["hv_max_date"]),
        "IvMax": number(hv["iv_max"], 1), "IvMaxDate": date(hv["iv_max_date"]),
        "SmileN": number(smile["n"], 0), "SmileAll": number(smile["n_all"], 0), "SmileF": number(smile["spot_fut"], 0),
        "SmileAtmNear": number(smile["atm"][smile["show"][0]], 1), "SmileAtmFar": number(smile["atm"][smile["show"][-1]], 1),
        "SmilePutNear": number(smile["put_wing_near"], 1), "SmileCallNear": number(smile["call_wing_near"], 1),
        "SmilePutFar": number(smile["put_wing_far"], 1), "SmileCallFar": number(smile["call_wing_far"], 1),
        "RvDays": number(rv["n_days"], 0), "RvVolFive": number(rv["vol5"], 1), "RvVolThirty": number(rv["vol30"], 1),
        "RvVolHour": number(rv["vol60"], 1), "RvVolDay": number(rv["vol1d"], 1), "RvMax": number(rv["max_vol"], 1),
        "RvMaxDate": date(rv["max_day"]), "RvMin": number(rv["min_vol"], 1), "RvSdRatio": number(rv["sd_ratio_rv"], 2),
    }
    for (_, w, mean, sd, L) in stop:
        values[f"StopL{str(w).replace('.', 'p')}"] = number(L, 2)
    for (_, w, mean, sd, L) in delta:
        values[f"DeltaL{str(w).replace('.', 'p')}"] = number(L, 2)
    for row in approx["rows"]:
        if abs(row[0] - 1) < 1e-9 or abs(row[0] - 2) < 1e-9:
            values["Exact" + ("One" if row[0] < 1.5 else "Two")] = f"{row[6]:.10f}"
    with (ROOT / "chapter_values.tex").open("w") as out:
        for key, value in values.items():
            out.write(f"\\newcommand{{\\ChSix{alpha(key)}}}{{{value}}}\n")
    return values


def alpha(key):
    # Macro names may contain letters only: 0.25 -> ZeroTwoFive, 5 -> Five, 0.5 -> ZeroFive.
    words = {"0": "Zero", "1": "One", "2": "Two", "4": "Four", "5": "Five", "p": ""}
    out = ""
    for i, c in enumerate(key):
        if c.isdigit():
            out += words[c]
        elif c == "p" and i > 0 and key[i - 1].isdigit():
            continue
        else:
            out += c
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
