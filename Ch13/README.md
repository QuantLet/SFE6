# Chapter 13 · Time Series with Stochastic Volatility

Run `python reproduce.py` from this directory to regenerate the chapter figures, the table bodies in `tables/` and the numbers used in LaTeX (`chapter_values.tex`); it takes about 25 seconds. Each Quantlet folder contains its Metainfo.txt, executable Python script, requirements, CSV output, the observations where it uses data, and a figure in PNG and PDF formats where the example has one. A single folder can be copied and run on its own. The verified environment used Python 3.13.9, NumPy 2.3.5, SciPy 1.16.3, Matplotlib 3.10.6 and arch 8.0.0; all simulations use the seed 2026.

## Data and conventions

- **DAX.** Daily closes of the performance index from EODHD, 1 December 2016 to 30 November 2026; SFEigarch and SFEvolForecast use the history from December 2005.
- **FTSE 100.** The iShares Core FTSE 100 ETF, dividend-adjusted closes (EODHD), as a proxy of the total return index. Stocks: dividend-adjusted closes (EODHD).
- **VIX and S&P 500.** SFEvolForecast only.
- **Bitcoin.** SFEharRV: BTC/USDT 5-minute prices of Binance, January 2018 to November 2026, reduced to daily closes and realised variances by `build_observations.py`.
- **Returns** are log returns in percent. GARCH(p,q) has p lags of the variance and q lags of the squared errors.
- **TGARCH** is the model of Glosten, Jagannathan and Runkle (delta = 2). Standard errors are robust (QML).
- The fifth-edition Quantlets SFElikgarch_1/_2 are merged into SFElikgarch, SFEvolnonparest into SFEvolgarchest.

## Quantlets

| Quantlet folder | Example or result |
| --- | --- |
| [SFEtimewn](SFEtimewn/) | Gaussian white noise, n = 1000 (Figure 13.1). |
| [SFEtimegarch](SFEtimegarch/) | Simulated GARCH(1,1) process with its conditional volatility band, driven by the noise of SFEtimewn (Figure 13.2). |
| [SFEtimeret](SFEtimeret/) | Daily log returns of the DAX and the FTSE 100, December 2016 to November 2026 (Figure 13.3). |
| [SFEtail](SFEtail/) | Largest returns and losses of the DAX and the FTSE 100 on a log-log scale with least squares lines (Figure 13.4). |
| [SFElshill](SFElshill/) | Least squares and Hill estimators of the tail index for two indices and 40 German and British stocks (Tables 13.1 and 13.2). |
| [SFElikarch1](SFElikarch1/) | Conditional log-likelihood of 20 generated ARCH(1) processes for n = 100 and n = 1000 (Figure 13.5). |
| [SFEarch1qml](SFEarch1qml/) | Monte Carlo study of the QML estimator of an ARCH(1) model with alpha = 0.9 (Table 13.3). |
| [SFEkurgarch](SFEkurgarch/) | Contour lines of the kurtosis of a GARCH(1,1) process with normal innovations (Figure 13.6). |
| [SFElikgarch](SFElikgarch/) | Contour lines and profile of the log-likelihood of a generated GARCH(1,1) process (Figure 13.7). |
| [SFEgarchest](SFEgarchest/) | AR(1) models with GARCH, TGARCH and EGARCH errors and news impact curves for DAX and FTSE 100 returns (Table 13.4, Figure 13.8). |
| [SFEigarch](SFEigarch/) | Rolling GARCH(1,1) estimates and long-horizon variance forecasts for the DAX since 2005, and the effect of a structural break on the persistence (Figure 13.9). |
| [SFEvolgarchest](SFEvolgarchest/) | GARCH(1,1) and one-sided kernel estimates of the next-day volatility of the DAX and the FTSE 100 (Figure 13.10). |
| [SFEvolForecast](SFEvolForecast/) | QLIKE comparison of historical, EWMA, GARCH, TGARCH, HAR and VIX variance forecasts for the DAX and the S&P 500 (Table 13.5). |
| [SFEharRV](SFEharRV/) | HAR regressions with realised variances from 5-minute bitcoin prices against GARCH models of daily returns (Table 13.6). |
| [SFEmvol01](SFEmvol01/) | Descriptive statistics of DAX and FTSE 100 returns on common trading days (Table 13.7). |
| [SFEmvol02](SFEmvol02/) | BEKK, CCC and DCC models for DAX and FTSE 100 returns (Table 13.8, Figures 13.11 and 13.12). |
| [SFEmvol03](SFEmvol03/) | Simulated variances and covariance of a bivariate BEKK model and of two independent GARCH processes (Figure 13.13). |
| [SFEcogarch](SFEcogarch/) | Simulation, filtering and pseudo maximum likelihood estimation of a COGARCH(1,1) process at irregular times (Figure 13.14, Table 13.9). |

## Checking answers

`reproduce.py` stops with an error if a Quantlet no longer reproduces the properties the text relies on.
