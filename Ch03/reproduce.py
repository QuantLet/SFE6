"""Regenerate Chapter 3 from its eight independently runnable QuantLets."""
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_quantlet(name):
    return runpy.run_path(str(ROOT / name / (name + ".py")))


def number(value, digits=2):
    # Thin spaces group thousands, as elsewhere in the book.
    return f"{value:,.{digits}f}".replace(",", r"\,")


def main():
    package = load_quantlet("SFElognormal")
    lognormal = package["main"]()
    binomial = load_quantlet("SFEBinomial")["main"]()
    clt = load_quantlet("SFEclt")["main"]()
    moments = load_quantlet("SFEreturnMoments")["main"]()
    btc = load_quantlet("SFEbtcReturnMoments")["main"]()
    # Bitcoin is more volatile than the S&P 500 and its daily returns are heavy-tailed too.
    assert btc["annual_vol"] > moments["daily"]["annual_vol"] and btc["kurtosis"] > 3
    corr = load_quantlet("SFEcorr")["main"]()
    fx = load_quantlet("SFEfxReturns")["main"]()
    dax = load_quantlet("SFEsumm")["main"]()
    # Monthly DAX returns are heavy-tailed, as in the fifth edition (kurtosis above 3).
    assert dax["kurtosis"] > 3 and dax["worst_month"] == "2011-08"

    # The tree and the lognormal law share the mean of S_T, the forward price of Chapter 2.
    assert abs(lognormal["mean"] - package["S0"] * 2.718281828459045 ** (package["RATE"] * package["T"])) < 1e-6
    # The one-period tree is the binary model of Chapter 2; many steps approach Black-Scholes.
    assert abs(clt["price_1"] - 29.03) < .005 and abs(clt["price_500"] - clt["black_scholes"]) < .05
    # The continuity correction brings the normal approximation close to the binomial probability.
    assert abs(binomial["prob_normal_cc"] - binomial["prob_binomial"]) < abs(binomial["prob_normal"] - binomial["prob_binomial"])

    p, d, m = package, moments["daily"], moments["monthly"]
    values = {
        "SpotStart": number(p["S0"]), "SpotEnd": number(p["ST"]), "RatePct": number(100 * p["RATE"], 4),
        "HistVol": number(100 * p["SIGMA"]),
        "LogMu": number(lognormal["mu"], 4), "LogSd": number(lognormal["sd_log"], 4),
        "LogMean": number(lognormal["mean"]), "LogMedian": number(lognormal["median"]),
        "LogSdPrice": number(lognormal["sd"]), "LogLower": number(lognormal["lower95"]),
        "LogUpper": number(lognormal["upper95"]), "LogSkew": number(lognormal["skewness"]),
        "ProbBelowPct": number(100 * lognormal["prob_below_strike"], 1),
        "CloseQuantilePct": number(100 * lognormal["close_quantile"], 1),
        "BinUp": number(binomial["up"], 4), "BinP": number(binomial["p"], 4),
        "BinMean": number(binomial["mean"]), "BinVar": number(binomial["variance"]),
        "BinXstar": str(binomial["x_star"]), "BinNodeLow": number(binomial["price_at_x_star"]),
        "BinNodeHigh": number(binomial["price_above"]), "BinProb": number(binomial["prob_binomial"], 4),
        "BinNormal": number(binomial["prob_normal"], 4), "BinNormalCC": number(binomial["prob_normal_cc"], 4),
        "CltBS": number(clt["black_scholes"]), "CltOne": number(clt["price_1"]),
        "CltTen": number(clt["price_10"]), "CltNinety": number(clt["price_90"]),
        "CltDistTen": number(clt["distance_10"], 3), "CltDistNinety": number(clt["distance_90"], 3),
        "CltDistFiveHundred": number(clt["distance_500"], 3),
        "DayN": number(d["n"], 0), "DaySd": number(d["sd"], 4), "DayVolPct": number(100 * d["annual_vol"], 1),
        "DaySkew": number(d["skewness"]), "DayKurt": number(d["kurtosis"]),
        "DayWorstPct": number(100 * d["worst_return"], 1), "DayBeyond": str(d["count_beyond_4sd"]),
        "DayBeyondNormal": number(d["normal_expected_beyond_4sd"]),
        "BtcN": number(btc["n"], 0), "BtcSd": number(btc["sd"], 4), "BtcVolPct": number(100 * btc["annual_vol"], 1),
        "BtcSkew": number(btc["skewness"]), "BtcKurt": number(btc["kurtosis"]),
        "BtcWorstPct": number(100 * btc["worst_return"], 1), "BtcBeyond": str(btc["count_beyond_4sd"]),
        "BtcBeyondNormal": number(btc["normal_expected_beyond_4sd"]),
        "MonN": str(m["n"]), "MonSd": number(m["sd"], 4), "MonVolPct": number(100 * m["annual_vol"], 1),
        "MonSkew": number(m["skewness"]), "MonKurt": number(m["kurtosis"]),
        "CorrN": str(corr["n"]), "Corr": number(corr["corr"]), "CorrVolA": number(100 * corr["vol_amzn"], 1),
        "CorrVolB": number(100 * corr["vol_spx"], 1), "CorrVarA": number(1e4 * corr["var_amzn"]),
        "CorrVarB": number(1e4 * corr["var_spx"]), "CorrCov": number(1e4 * corr["cov"]),
        "CorrVarSum": number(1e4 * corr["var_sum"]), "CorrVarIndep": number(1e4 * corr["var_sum_if_independent"]),
        "CorrBeta": number(corr["beta"]),
        "FxN": number(fx["n"], 0),
        "DaxN": str(dax["n"]), "DaxSd": number(dax["sd"], 3), "DaxVol": number(dax["annual_vol"], 3),
        "DaxKurt": number(dax["kurtosis"], 3), "DaxSkew": number(dax["skewness"]),
        "DaxWorstPct": number(100 * dax["worst_return"], 1),
    }
    lines = [r"\newcommand{\ChThree" + key + "}{" + value + "}" for key, value in values.items()]
    (ROOT / "chapter_values.tex").write_text("\n".join(lines) + "\n")
    print("Reproduced eight QuantLets and verified the Chapter 3 distribution, moment and correlation results.")


if __name__ == "__main__":
    main()
