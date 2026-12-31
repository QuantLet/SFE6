# Chapter 20 · Volatility Risk of Option Portfolios

Run `python reproduce.py` from this directory to regenerate the chapter figures, the table bodies in `tables/` and the numbers used in LaTeX (`chapter_values.tex`); it takes a few seconds. Each Quantlet folder contains its Metainfo.txt, executable Python script, pinned requirements and generated outputs.

## Data and conventions

The Quantlets import data and functions from each other, so keep the folders next to each other. `SFEVolaPCA` contains the data.

- **`SFEVolaPCA/observations_vdax.csv`**: closing values of the eight VDAX sub-indices (1 to 24 months), 440 days from 18 March 1996 to 19 December 1997, the data of the fifth edition (`implvola.dat` in QuantLet/SFE).
- **`SFEVolaPCA/observations_vix.csv`**: volatility indices VIX9D, VIX, VIX3M, VIX6M and VIX1Y (historical data published by Cboe), S&P 500 and 3-month Treasury bill rate (EODHD), 4 January 2011 to 30 November 2026, days on which all series are available.
- **VSTOXX** and its sub-indices, 1999 to February 2016: the file is not part of this repository; `SFEVolaPCA.py` downloads it from stoxx.com when it is run for the first time.
- **`SFEvolsurfKernel/observations_dax.csv`**: 236 DAX options of one day, the data of the fifth edition (`volsurfdata2.dat` in QuantLet/SFE); **`observations_btc.csv`**: bitcoin options on Deribit, 12 December 2026, from `Ch06/SFEVolSurfPlot`.
- Volatilities are in percent. Vega is the profit per volatility point. Forecasts use past data only. Seed 2026.

## Quantlets

| Quantlet folder | Example or result |
| --- | --- |
| [SFEvolsurfKernel](SFEvolsurfKernel/) | Implied volatility surfaces of DAX and bitcoin options, local linear smoothing (Figure 20.1). |
| [SFEVolaTermStructure](SFEVolaTermStructure/) | Term structure of implied volatilities at the money: VDAX sub-indices and volatility indices of the S&P 500 (Figure 20.2). |
| [SFEVolaCov](SFEVolaCov/) | Covariance matrix of the first differences of the VDAX sub-indices and unit root tests (Table 20.1). |
| [SFEVolaPCA](SFEVolaPCA/) | Principal components of the term structure of implied volatilities; data and functions of the chapter (Tables 20.2 and 20.3). |
| [SFEPCA](SFEPCA/) | Loadings of the first three principal components of the changes of implied volatilities (Figure 20.3). |
| [SFEvolaStability](SFEvolaStability/) | Stability of the principal components of implied volatilities: tests of eigenvalues and rolling windows (Table 20.4, Figure 20.4). |
| [SFEstraddleRisk](SFEstraddleRisk/) | Daily profit and loss of straddle portfolios: full valuation and Taylor approximations (Table 20.5, Figure 20.5). |
| [SFEmaxLoss](SFEmaxLoss/) | Maximum Loss over an ellipse of two principal components (Table 20.6, Figure 20.6). |
| [SFEvolaBacktest](SFEvolaBacktest/) | Backtest of the 99% VaR and the Maximum Loss of volatility portfolios (Table 20.7, Figure 20.7). |

## Checking answers

`reproduce.py` stops with an error if a Quantlet no longer reproduces the properties the text relies on.
