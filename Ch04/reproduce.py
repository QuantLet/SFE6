"""Regenerate Chapter 4 from its six independently runnable QuantLets."""
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_quantlet(name):
    return runpy.run_path(str(ROOT / name / (name + ".py")))


def number(value, digits=2):
    # Thin spaces group thousands, as elsewhere in the book.
    return f"{value:,.{digits}f}".replace(",", r"\,")


def main():
    binomp = load_quantlet("SFEBinomp")["main"]()
    binomv = load_quantlet("SFEbinomv")["main"]()
    trinomp = load_quantlet("SFETrinomp")["main"]()
    walk = load_quantlet("SFEupDownWalk")["main"]()
    vr = load_quantlet("SFEvarianceRatio")["main"]()
    geom = load_quantlet("SFEgeomWalk")["main"]()

    # Section 4.1: sd(X_100) = 10 for p = 1/2 and Var(Z_1) = 1/2 for the trinomial process with p = q = 1/4.
    assert abs(binomp["summary"][0][2] - 10) < 1e-12 and abs(trinomp["var_z"] - .5) < 1e-12
    # The normal law fits the centre of the binomial distribution but not its tails.
    assert binomv["max_gap_central"] < .2 and binomv["log_binomial_100"] < binomv["log_normal_100"] - 10
    # A recombining geometric walk is stable on average for p = 1/(u+1), below the risk-neutral p.
    assert geom["p_stable"] < geom["p_risk_neutral"] < .5

    s, b = walk["SP500"], walk["BTC"]
    vs, vb = vr["SP500"], vr["BTC-USD.CC"]
    values = {
        "UpN": number(s["n"], 0), "UpUp": number(s["up"], 0), "UpDown": number(s["down"], 0),
        "UpFlat": str(s["flat"]), "UpFlatDays": "day" if s["flat"] == 1 else "days", "UpP": number(s["p_hat"], 3), "UpFinal": str(s["final"]),
        "UpBand": number(s["band_symmetric"], 0), "UpZ": number(s["z_symmetric"], 1),
        "BtcUpN": number(b["n"], 0), "BtcUpP": number(b["p_hat"], 3), "BtcUpFinal": str(b["final"]),
        "BtcUpBand": number(b["band_symmetric"], 0), "BtcUpZ": number(b["z_symmetric"], 1),
        "SpxVr": number(vs["vr10"]), "SpxVrSe": number(vs["vr10_se"], 3), "SpxVrSeRob": number(vs["vr10_se_robust"], 3),
        "BtcVr": number(vb["vr10"]), "BtcVrSeRob": number(vb["vr10_se_robust"], 3),
        "SpxAcf": number(vs["acf1"], 3), "SpxAcfEx": number(vs["acf1_without_2020"], 3),
        "SpxAcfSq": number(vs["acf1_squared"], 2), "BtcAcf": number(vb["acf1"], 3),
        "BtcAcfSq": number(vb["acf1_squared"], 2), "AcfBand": number(vs["acf_band"], 3),
        "GeoSpot": number(geom["spot_start"]), "GeoSigma": number(100 * geom["sigma"]),
        "GeoUp": number(geom["up"], 4), "GeoDown": number(geom["down"], 4),
        "GeoPStable": number(geom["p_stable"], 4), "GeoPRn": number(geom["p_risk_neutral"], 4),
        "GeoMedian": number(geom["median_final_stable"]),
        "BinvLogB": number(binomv["log_binomial_100"], 1), "BinvLogN": number(binomv["log_normal_100"], 1),
    }
    lines = [r"\newcommand{\ChFour" + key + "}{" + value + "}" for key, value in values.items()]
    (ROOT / "chapter_values.tex").write_text("\n".join(lines) + "\n")
    print("Reproduced six QuantLets and verified the Chapter 4 random walk results.")


if __name__ == "__main__":
    main()
