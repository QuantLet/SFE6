"""Regenerate Chapter 5 from its eight independently runnable Quantlets."""
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_quantlet(name):
    return runpy.run_path(str(ROOT / name / (name + ".py")))


def number(value, digits=2):
    # Thin spaces group thousands, as elsewhere in the book.
    return f"{value:,.{digits}f}".replace(",", r"\,")


def day(d):
    # Dates as in the text, e.g. 16 March 2020.
    return f"{d.day} {d:%B %Y}"


def main():
    wiener = load_quantlet("SFEWienerProcess")["main"]()
    dens = load_quantlet("SFEwienerdens")["main"]()
    load_quantlet("SFESimCIR")["main"]()
    load_quantlet("SFEGBMProcess")["main"]()
    logn = load_quantlet("SFELogNormal")["main"]()
    ito = load_quantlet("SFEitoDrift")["main"]()
    qv = load_quantlet("SFEquadVariation")["main"]()
    vix = load_quantlet("SFEvixOU")["main"]()

    # Var(W_1) = 1 and Cov(W_1, W_0.5) = 0.5 within simulation error.
    assert abs(wiener["var1"] - 1) < .05 and abs(wiener["cov"] - .5) < .05
    # The lognormal density of exp(Z) peaks at exp(-1) with height exp(-1/2)/sqrt(2 pi) * e = 0.658.
    assert abs(logn["mode"] - .3679) < 1e-4 and abs(logn["max"] - .6577) < 1e-4
    # Ito correction: mu - mu* is close to sigma^2/2 for both series.
    for res in ito.values():
        assert abs(res["gap"] - res["half_sigma2"]) < .01
    # VIX: both fits mean-revert within weeks, and the Feller condition holds for the CIR fit.
    assert vix["cir"]["feller"] > vix["cir"]["sigma2"] and vix["ou"]["half_life_days"] < 60

    s, b = ito["SP500"], ito["BTC-USD.CC"]
    ou, cir = vix["ou"], vix["cir"]
    table = qv["table"]
    r20 = table[table[:, 0] == 2020][0]
    values = {
        "WienerN": number(wiener["paths"], 0), "WienerVar": number(wiener["var1"], 3), "WienerCov": number(wiener["cov"], 3),
        "DensX": number(dens["x"], 3), "DensA": number(dens["a"], 3), "DensB": number(dens["b"], 3),
        "DensP": number(dens["prob"], 3),
        "SpxMu": number(100 * s["mu"], 1), "SpxMuStar": number(100 * s["mu_star"], 1), "SpxSigma": number(100 * s["sigma"], 1),
        "SpxHalfVar": number(100 * s["half_sigma2"], 1), "SpxN": number(s["n"], 0),
        "BtcMu": number(100 * b["mu"], 1), "BtcMuStar": number(100 * b["mu_star"], 1), "BtcSigma": number(100 * b["sigma"], 1),
        "BtcHalfVar": number(100 * b["half_sigma2"], 1), "BtcN": number(b["n"], 0),
        "QvDaily": number(qv["mean"][0], 4), "QvWeekly": number(qv["mean"][1], 4), "QvMonthly": number(qv["mean"][2], 4),
        "QvRatio": number(qv["ratio"], 2), "QvDailyTwenty": number(r20[2], 3), "QvMonthlyTwenty": number(r20[4], 3),
        "QvVolDaily": number(100 * qv["mean"][0] ** .5, 1), "QvVolMonthly": number(100 * qv["mean"][2] ** .5, 1),
        "VixN": number(vix["n"], 0), "VixMean": number(vix["mean"], 1), "VixMax": number(vix["max"], 1),
        "OuAlpha": number(ou["alpha"], 1), "OuMu": number(ou["mu"], 1), "OuSigma": number(ou["sigma"], 1),
        "OuPhi": number(ou["phi"], 4), "OuHalf": number(ou["half_life_days"], 0),
        "CirAlpha": number(cir["alpha"], 1), "CirMu": number(cir["mu"], 1), "CirSigma": number(cir["sigma"], 2),
        "CirHalf": number(cir["half_life_days"], 0), "CirFeller": number(cir["feller"], 0), "CirSigmaSq": number(cir["sigma2"], 1),
        "VixSdLow": number(vix["sd_low"], 2), "VixSdHigh": number(vix["sd_high"], 2),
        "VixLevelLow": number(vix["level_low"], 1), "VixLevelHigh": number(vix["level_high"], 1),
        "VixSdRatio": number(vix["sd_high"] / vix["sd_low"], 1),
        "VixCirRatio": number((vix["level_high"] / vix["level_low"]) ** .5, 1),
        "VixGbmRatio": number(vix["level_high"] / vix["level_low"], 1),
        "VixDaysLow": number(vix["days_low"], 0), "VixDaysHigh": number(vix["days_high"], 0),
        "WienerSteps": number(wiener["steps"], 0), "WienerCheckSteps": number(wiener["check_steps"], 0),
        "BtcHalfVarShare": number(100 * b["half_sigma2"] / b["mu"], 0),
        "VixStart": day(vix["start"]), "VixEnd": day(vix["end"]),
        "VixMaxDate": day(vix["max_date"]), "VixMaxMonth": f"{vix['max_date']:%B %Y}",
        "VixMaxLate": number(vix["max_late"], 2), "VixMaxLateDate": day(vix["max_late_date"]),
        "SpxStart": day(s["start"]), "SpxEnd": day(s["end"]), "BtcStart": day(b["start"]), "BtcEnd": day(b["end"]),
        "QvLastStart": f"{qv['first'].day} {qv['first']:%B}", "QvEnd": day(qv["last"]), "QvLastYear": str(qv["last"].year),
    }
    lines = [r"\newcommand{\ChFive" + key + "}{" + value + "}" for key, value in values.items()]
    (ROOT / "chapter_values.tex").write_text("\n".join(lines) + "\n")
    print("Reproduced eight Quantlets and verified the Chapter 5 results.")


if __name__ == "__main__":
    main()
