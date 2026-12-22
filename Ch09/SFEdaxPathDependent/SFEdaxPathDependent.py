"""Asian, lookback, cliquet and chooser options on the DAX, 27 August to 25 November 2026 (Figure 9.4, Table 9.5).

All contracts start at the close of 27 August 2026 and expire on 25 November 2026; inputs as in SFEdaxTurbo
(DAX performance index, b = r, sigma from the 60 daily log returns before the start, r = one-year ECB AAA rate).
Values are for one DAX point = 1 EUR, divided by 100 (ratio 0.01) as for the turbo certificates.

  Fixed strike Asian call   max(A - K, 0), K = S0, A = mean of the daily closes after the start.
                            Monte Carlo with the geometric average as control variate (Kemna and Vorst, 1990).
  Average strike call       max(S_T - A, 0), Monte Carlo.
  Floating lookback put     max(M_T - S_T, 0), closed form of Section 9.5 with the corrected y2, y3, and the
                            discretely monitored value by Monte Carlo (daily closes, as in the contract).
  Cliquet call              three monthly resets: sum of max(S_ti - S_t(i-1), 0); value S0 sum c(1, 1, dt_i).
  Chooser                   choice between call and put at T0 = 26 October 2026, K = S0:
                            V = C(S0, K, T) + P(S0, K exp(-r (T - T0)), T0)  (Rubinstein, 1991).
Monte Carlo: 400 000 paths of the daily closes, seed 2026.

Author: Daniel Traian Pele
"""
import csv
import datetime as dt
import statistics
from math import erf, exp, log, sqrt
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
SEED = 2026

START, END = "2026-08-27", "2026-11-25"


def history(series):
    with (OUTPUT / "observations.csv").open() as data:
        return {row["date"]: float(row["value"]) for row in csv.DictReader(data) if row["series"] == series}


def Phi(x):
    return .5 * (1 + erf(x / sqrt(2)))


def black_scholes(S, K, tau, sigma, r, put=False):
    """European call or put without dividends (b = r)."""
    if tau <= 0:
        return max(K - S, 0.) if put else max(S - K, 0.)
    d1 = (log(S / K) + (r + sigma ** 2 / 2) * tau) / (sigma * sqrt(tau))
    d2 = d1 - sigma * sqrt(tau)
    call = S * Phi(d1) - K * exp(-r * tau) * Phi(d2)
    return call - S + K * exp(-r * tau) if put else call


def volatility(prices, periods=252):
    """Annualised standard deviation of the 60 daily log returns before START."""
    pre = [prices[d] for d in sorted(prices) if d <= START][-61:]
    if len(pre) != 61:
        raise ValueError("A full window of 60 daily log returns is required.")
    return statistics.stdev(log(b / a) for a, b in zip(pre, pre[1:])) * sqrt(periods)


def year_fraction(a, b):
    return (dt.date.fromisoformat(b) - dt.date.fromisoformat(a)).days / 365


def dax_inputs():
    """DAX (performance index, dividends reinvested, so b = r) and the euro rate on 27 August 2026."""
    dax = history("GDAXI.INDX")
    return dax, volatility(dax), history("ECB.AAA.SR_1Y")[START] / 100, year_fraction(START, END)


def style(plt):
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(OUTPUT / f"{name}.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / f"{name}.png", dpi=180, transparent=True)

CHOICE, RESETS = "2026-10-26", ["2026-09-25", "2026-10-26", END]


def lookback_put(S, M, tau, sigma, r):
    """Floating strike lookback put, continuous monitoring (Goldman, Sosin and Gatto, 1979)."""
    a, st = 2 * r / sigma ** 2, sigma * sqrt(tau)
    y1 = (log(S / M) + (r + sigma ** 2 / 2) * tau) / st
    y2 = (log(S / M) - (r - sigma ** 2 / 2) * tau) / st
    y3 = (log(M / S) - (r - sigma ** 2 / 2) * tau) / st
    return S * (Phi(y1) * (1 + 1 / a) - 1) + M * exp(-r * tau) * (Phi(y3) - (M / S) ** (a - 1) * Phi(y2) / a)


def lookback_put_fifth_edition(S, M, tau, sigma, r):
    """The formula as printed in the fifth edition (r + sigma^2/2 in y2 and y3)."""
    a, st = 2 * r / sigma ** 2, sigma * sqrt(tau)
    y1 = (log(S / M) + (r + sigma ** 2 / 2) * tau) / st
    y2 = (log(S / M) - (r + sigma ** 2 / 2) * tau) / st
    y3 = (log(M / S) - (r + sigma ** 2 / 2) * tau) / st
    return S * (Phi(y1) * (1 + 1 / a) - 1) + M * exp(-r * tau) * (Phi(y3) - (M / S) ** (a - 1) * Phi(y2) / a)


def simulate(S0, times, sigma, r, paths=400_000):
    rng = np.random.default_rng(SEED)
    h = np.diff(np.concatenate([[0.], times]))
    z = rng.standard_normal((paths, len(times)))
    return S0 * np.exp(np.cumsum((r - sigma ** 2 / 2) * h + sigma * np.sqrt(h) * z, axis=1))


def mean_se(x):
    return float(x.mean()), float(x.std() / sqrt(len(x)))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    style(plt)

    dax, sigma, r, tau = dax_inputs()
    S0 = dax[START]
    days = [d for d in sorted(dax) if START < d <= END]
    times = np.array([year_fraction(START, d) for d in days])
    n, disc = len(days), exp(-r * tau)
    paths = simulate(S0, times, sigma, r)
    ST = paths[:, -1]

    # fixed strike Asian call with geometric control variate
    A, G = paths.mean(axis=1), np.exp(np.log(paths).mean(axis=1))
    asian = disc * np.maximum(A - S0, 0)
    geo = disc * np.maximum(G - S0, 0)
    mu_g = log(S0) + (r - sigma ** 2 / 2) * times.mean()
    var_g = sigma ** 2 * np.minimum.outer(times, times).sum() / n ** 2
    d1 = (mu_g - log(S0) + var_g) / sqrt(var_g)
    geo_exact = disc * (exp(mu_g + var_g / 2) * Phi(d1) - S0 * Phi(d1 - sqrt(var_g)))
    beta = np.cov(asian, geo)[0, 1] / geo.var()
    asian_cv = asian - beta * (geo - geo_exact)
    asian_value, asian_se = mean_se(asian_cv)
    plain_asian, plain_se = mean_se(asian)

    avg_strike, avg_strike_se = mean_se(disc * np.maximum(ST - A, 0))
    M = np.maximum(paths.max(axis=1), S0)
    lookback_daily, lookback_daily_se = mean_se(disc * (M - ST))
    lookback_cont = lookback_put(S0, S0, tau, sigma, r)
    lookback_old = lookback_put_fifth_edition(S0, S0, tau, sigma, r)

    reset_t = [0.] + [year_fraction(START, d) for d in RESETS]
    cliquet = S0 * sum(black_scholes(1., 1., b - a, sigma, r) for a, b in zip(reset_t, reset_t[1:]))
    T0 = year_fraction(START, CHOICE)
    chooser = black_scholes(S0, S0, tau, sigma, r) + black_scholes(S0, S0 * exp(-r * (tau - T0)), T0, sigma, r, put=True)
    call = black_scholes(S0, S0, tau, sigma, r)

    obs = np.array([dax[d] for d in days])
    A_obs, M_obs, S_T = obs.mean(), max(obs.max(), S0), dax[END]
    reset_prices = [S0] + [dax[d] for d in RESETS]
    choice_call = black_scholes(dax[CHOICE], S0, year_fraction(CHOICE, END), sigma, r)
    choice_put = black_scholes(dax[CHOICE], S0, year_fraction(CHOICE, END), sigma, r, put=True)
    table = [
        ("Plain vanilla call", call, None, max(S_T - S0, 0)),
        ("Fixed strike Asian call", asian_value, asian_se, max(A_obs - S0, 0)),
        ("Average strike call", avg_strike, avg_strike_se, max(S_T - A_obs, 0)),
        ("Lookback put, continuous", lookback_cont, None, None),
        ("Lookback put, daily", lookback_daily, lookback_daily_se, M_obs - S_T),
        ("Cliquet call, 3 resets", cliquet, None, sum(max(b - a, 0) for a, b in zip(reset_prices, reset_prices[1:]))),
        ("Chooser, T0 = 26 Oct", chooser, None, max(S0 - S_T, 0) if choice_put > choice_call else max(S_T - S0, 0)),
    ]
    with (OUTPUT / "SFEdaxPathDependent.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["option", "value_27Aug_EUR", "mc_std_error", "payoff_25Nov_EUR"])
        for name, v, se, pay in table:
            writer.writerow([name, round(.01 * v, 4), "" if se is None else round(.01 * se, 4),
                             "" if pay is None else round(.01 * pay, 4)])

    x = [dt.date.fromisoformat(START)] + [dt.date.fromisoformat(d) for d in days]
    path = np.concatenate([[S0], obs])
    run_avg = np.concatenate([[np.nan], np.cumsum(obs) / np.arange(1, n + 1)])
    run_max = np.maximum.accumulate(path)
    fig, ax = plt.subplots(figsize=(5.5, 3.3), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    ax.plot(x, path, color="#BA007C", lw=1.1, label="DAX close $S_t$ (observed)")
    ax.plot(x, run_max, color="#0057D9", lw=1.1, drawstyle="steps-post", label="Running maximum $M_t$")
    ax.plot(x, run_avg, color="#E84A00", lw=1.1, label="Running average $A_t$")
    ax.set_ylabel("Index points")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.set_xlim(x[0], x[-1])
    fig.legend(loc="outside lower center", ncols=3, frameon=False, fontsize=7.5)
    save(fig, "SFEdaxPathDependent")
    plt.close(fig)
    return {"S0": S0, "S_T": S_T, "A_obs": A_obs, "M_obs": M_obs, "monitoring_days": n, "asian_plain": plain_asian,
            "asian_plain_se": plain_se, "geo_exact": geo_exact, "lookback_old": lookback_old,
            "choice_call": choice_call, "choice_put": choice_put, "reset_prices": reset_prices,
            "table": [(name, v, se, pay) for name, v, se, pay in table]}


if __name__ == "__main__":
    out = main()
    for k, v in out.items():
        if k != "table":
            print(f"{k:>16}: {v}")
    for row in out["table"]:
        print(row)
