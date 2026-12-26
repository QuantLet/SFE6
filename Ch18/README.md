# Chapter 18 · Statistics of Extreme Risks

Run `python reproduce.py` from this directory to regenerate the chapter figures, the table bodies in `tables/` and the numbers used in LaTeX (`chapter_values.tex`); it takes about 10 seconds on a computer with 18 cores. Each Quantlet folder contains its Metainfo.txt, executable Python script, pinned requirements and generated outputs.

## Data and conventions

All data are in `SFEclose/observations.csv` (EODHD, adjusted closes). The Quantlets import the data and the estimators from each other, so keep the folders next to each other: `SFEtailGEV` (GEV), `SFEtailGPareto` (POT), `SFEhillquantile` (Hill), `SFEextremalIndex`. `SFEvarEVTparams` reads the file `parameters.npz` written by `SFEvarEVTbacktest`.

- **Stocks.** Bayer, BMW, Siemens and Volkswagen (ordinary share), Xetra, January 2000 to November 2026. The closing price of Bayer on 16 June 2000 is 27% below the neighbouring prices; the fifth edition, based on another vendor, contains the same value, and it is kept.
- **Indices and bitcoin.** S&P 500 from December 1927, DAX from January 2000, bitcoin in USD from December 2014, all until November 2026.
- Losses are negative log returns in percent. The portfolio invests equal amounts in the four stocks every day. VaR forecasts are one day ahead and use past data only. Seed 2026.

## Quantlets

| Quantlet folder | Example or result |
| --- | --- |
| [SFEclose](SFEclose/) | Closing prices of Bayer, BMW, Siemens and Volkswagen (Figure 18.1); data of all Quantlets of the chapter. |
| [SFEportlogreturns](SFEportlogreturns/) | Daily log returns of four stocks and their portfolio, summary statistics (Table 18.1, Figure 18.2). |
| [SFEportfolio](SFEportfolio/) | Normal PP plot and QQ plot of the portfolio returns (Figure 18.3). |
| [SFEdenport](SFEdenport/) | Relative frequency of large losses and gains on logarithmic scales (Figure 18.4). |
| [SFEevtexample](SFEevtexample/) | Illustration of block maxima and of excesses over a threshold (Figures 18.5 and 18.10). |
| [SFEevt1](SFEevt1/) | Densities of the Gumbel, Frechet and Weibull distributions (Figure 18.6). |
| [SFEevt2](SFEevt2/) | PP plots of pseudo random numbers with extreme value distributions (Figure 18.7). |
| [SFEtailGEV](SFEtailGEV/) | Block maxima of the portfolio losses: GEV estimation, PP plot and QQ plot (Figure 18.8). |
| [SFEreturnLevel](SFEreturnLevel/) | Return levels of the largest daily loss of a year of the S&P 500 and return period of the crash of 1987 (Figure 18.9). |
| [SFEgpdist](SFEgpdist/) | Densities of the generalised Pareto distribution (Figure 18.11). |
| [SFEtailGPareto](SFEtailGPareto/) | Excesses of the portfolio losses: GPD estimation, PP plot and QQ plot (Figure 18.12). |
| [SFEMeanExcessFun](SFEMeanExcessFun/) | Empirical mean excess function and the functions implied by the POT and Hill estimators (Figure 18.13). |
| [SFEthreshold](SFEthreshold/) | Tail parameter and Value at Risk as functions of the threshold: POT and Hill estimators (Figure 18.14). |
| [SFEhillquantile](SFEhillquantile/) | Tail parameter, Value at Risk and expected shortfall with six methods for four series (Table 18.2). |
| [SFEvarEVTbacktest](SFEvarEVTbacktest/) | Backtest of nine models for Value at Risk and expected shortfall: stocks, S&P 500 and bitcoin (Table 18.3, Figure 18.15). |
| [SFEvarEVTparams](SFEvarEVTparams/) | Parameters of the block maxima, POT and Hill models in moving windows (Figure 18.16). |
| [SFEextremalIndex](SFEextremalIndex/) | Extremal index of losses and GARCH residuals, declustering, extremal index of an ARCH(1) process (Figure 18.17). |

## Checking answers

`reproduce.py` stops with an error if a Quantlet no longer reproduces the properties the text relies on.
