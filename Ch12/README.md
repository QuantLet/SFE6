# Chapter 12 · ARIMA Time Series Models

Run `python reproduce.py` from this directory to regenerate the chapter figures, the table bodies in `tables/` and the numbers used in LaTeX (`chapter_values.tex`); it takes about 15 seconds. Each Quantlet folder contains its Metainfo.txt, executable Python script, requirements, CSV output, the observations where it uses data, and a figure in PNG and PDF formats where the example has one. A single folder can be copied and run on its own. The verified environment used Python 3.13.9, NumPy 2.3.5, SciPy 1.16.3, Matplotlib 3.10.6 and statsmodels 0.14.5; all simulations use the seed 2026.

## Data and conventions

- **DAX.** Daily closes of GDAXI.INDX (performance index) from EODHD, 1 December 2016 to 30 November 2026, the snapshot of Chapter 11; log returns in percent.
- **VIX.** Daily closes VIXCLS from FRED, 30 December 2016 to 25 November 2026, the snapshot of Chapter 5; the models use log VIX.
- **Signs.** X_t = a_1 X_{t-1} + ... + e_t + b_1 e_{t-1} + ..., as in the book and in statsmodels.
- **Figures 12.1-12.6** show the theoretical (partial) autocorrelations and those of one simulated path of length 1000.

## Quantlets

| Quantlet folder | Example or result |
| --- | --- |
| [SFEacfma1](SFEacfma1/) | ACF of MA(1) processes (Figure 12.1), Section 12.1 |
| [SFEacfma2](SFEacfma2/) | ACF of MA(2) processes (Figure 12.2), Section 12.1 |
| [SFEacfar1](SFEacfar1/) | ACF of AR(1) processes (Figure 12.3), Example 12.1 |
| [SFEacfar2](SFEacfar2/) | ACF of AR(2) processes (Figure 12.4), Example 12.2 |
| [SFEpacfar2](SFEpacfar2/) | PACF of AR(2) processes (Figure 12.5), Section 12.4 |
| [SFEpacfma2](SFEpacfma2/) | PACF of MA(2) processes (Figure 12.6), Section 12.4 |
| [SFEportmanteau](SFEportmanteau/) | Size of the portmanteau tests for i.i.d. and GARCH noise (Table 12.1), Section 12.6 |
| [SFEplotma1](SFEplotma1/) | Two MA(1) paths (Figure 12.7), Section 12.8 |
| [SFElikma1](SFElikma1/) | Exact and conditional log-likelihood of an MA(1) process (Figure 12.8), Section 12.8 |
| [SFEmaEstimators](SFEmaEstimators/) | Bias and RMSE of three MA(1) estimators (Table 12.2), Section 12.8 |
| [SFEarimaFit](SFEarimaFit/) | Order selection and diagnostics for DAX returns and log VIX (Table 12.3, Figure 12.9), Section 12.11 |
| [SFEarimaForecast](SFEarimaForecast/) | Rolling-origin forecasts against zero and no change (Table 12.4, Figure 12.10), Section 12.11 |

## Checking answers

`reproduce.py` stops with an error if a Quantlet no longer reproduces the properties the text relies on: the cut-off of the theoretical ACF and PACF, the size pattern of the portmanteau tests, the efficiency ranking of the MA(1) estimators, the orders chosen by the BIC, and the signs and significance of the forecast comparisons.
