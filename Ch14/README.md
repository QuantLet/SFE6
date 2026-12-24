# Chapter 14 · Long Memory Time Series

Run `python reproduce.py` from this directory to regenerate the chapter figures, the table bodies in `tables/` and the numbers used in LaTeX (`chapter_values.tex`); it takes about 30 seconds. Each Quantlet folder contains its Metainfo.txt, executable Python script, pinned requirements, observations where needed, and generated CSV/PDF/PNG outputs.

## Data and conventions

- **FTSE 100.** The iShares Core FTSE 100 ETF, dividend-adjusted closes (EODHD), 1 December 2016 to 30 November 2026.
- **Bayer, Siemens, Volkswagen.** Dividend-adjusted closes (EODHD), same period.
- **Bitcoin.** Daily realised variances from BTC/USDT 5-minute prices of Binance, January 2018 to November 2026, as in Ch13/SFEharRV.
- **Returns** are log returns in percent. Fractional processes are simulated exactly by circulant embedding. Seed 2026.
- **GSP** denotes the local Whittle estimator. The null hypothesis of the V/S test is short memory; it is rejected above 0.1869.
- The fifth-edition Quantlets SFEgphTestResults and SFEgseTestResults are merged into SFEgphTestResults.

## Quantlets

| Quantlet folder | Example or result |
| --- | --- |
| [SFEfbmplots](SFEfbmplots/) | Two paths of a standard fractional Brownian motion with Hurst exponents H = 0.2 and H = 0.8 (Figure 14.1). |
| [SFEfgnacf](SFEfgnacf/) | Fractional Gaussian noise with H = 0.2 and H = 0.8: paths, sample and theoretical autocorrelations (Figure 14.2). |
| [SFEarfima](SFEarfima/) | ARFIMA(1,d,1) processes with d = 0.4 and d = -0.4: paths, sample and theoretical autocorrelations (Figure 14.3). |
| [SFElmTests](SFElmTests/) | Monte Carlo study of the size and power of the R/S, V/S and Lobato-Robinson tests for long memory (Table 14.2). |
| [SFElmEstimators](SFElmEstimators/) | Bias and root mean squared error of the GPH, local Whittle and exact maximum likelihood estimators of d (Table 14.3). |
| [SFEcomplogreturns](SFEcomplogreturns/) | Daily log returns of the FTSE 100, Bayer, Siemens and Volkswagen, December 2016 to November 2026 (Figure 14.4). |
| [SFEfdescStat](SFEfdescStat/) | Descriptive statistics of the returns of the FTSE 100, Bayer, Siemens and Volkswagen (Table 14.4). |
| [SFEresvarTest](SFEresvarTest/) | V/S and Lobato-Robinson tests for long memory in absolute and squared returns (Table 14.5). |
| [SFEgphTestResults](SFEgphTestResults/) | GPH and local Whittle estimates of the memory parameter of absolute and squared returns (Table 14.6). |
| [SFElmSpurious](SFElmSpurious/) | Split-sample, KPSS and Phillips-Perron tests of long memory against spurious long memory (Table 14.7). |
| [SFECondVola](SFECondVola/) | GARCH, FIGARCH, HYGARCH, APARCH and FIAPARCH models with Student-t innovations for four return series (Table 14.8, Figure 14.5). |
| [SFElmRV](SFElmRV/) | Long memory of the realised variance of bitcoin and forecasts with ARFIMA, HAR and AR models (Table 14.9, Figure 14.6). |

## Checking answers

`reproduce.py` stops with an error if a Quantlet no longer reproduces the properties the text relies on.
