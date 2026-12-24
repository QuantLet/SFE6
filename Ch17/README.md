# Chapter 17 · Copulae and Value at Risk

Run `python reproduce.py` from this directory to regenerate the chapter figures, the table bodies in `tables/` and the numbers used in LaTeX (`chapter_values.tex`); it takes about one minute on a computer with 18 cores. Each Quantlet folder contains its Metainfo.txt, executable Python script, pinned requirements and generated outputs.

## Data and conventions

All data are in `SFEstaticCop/observations.csv`. The Quantlets import the data, the copula functions (`SFEstaticCop`), the rolling estimation (`SFEdynCop`), the simulation (`SFEVaRcopulaSIM2ptv`) and the hierarchical copulae (`SFEVaRHAC`) from each other, so keep the folders next to each other.

- **Stocks.** Adjusted closes of Merck, ThyssenKrupp and Volkswagen (ordinary share), Xetra, January 1996 to November 2026 (EODHD). The ThyssenKrupp price of 24 March 1998 is an error of the vendor (twice the neighbouring prices); the day is left out.
- **Country funds.** Adjusted closes of the exchange traded funds EWC, EWG, EWU and SPY, March 1996 to November 2026 (EODHD).
- **Cryptocurrencies.** Bitcoin and ether in USD, January 2017 to November 2026 (EODHD).
- Returns are log returns in percent. VaR forecasts are one day ahead and use past data only. Seed 2026.

## Quantlets

| Quantlet folder | Example or result |
| --- | --- |
| [SFEplotCop](SFEplotCop/) | Contours of bivariate densities with Gaussian, Clayton, Frank and Gumbel copulae and equal Kendall's tau (Figure 17.1). |
| [SFEfrechet](SFEfrechet/) | Frechet-Hoeffding bounds and product copula (Figure 17.2). |
| [SFEgaussCop](SFEgaussCop/) | Density and distribution function of the Gaussian copula (Figure 17.3). |
| [SFEtCop](SFEtCop/) | Density and distribution function of the t copula (Figure 17.4). |
| [SFEtailDep](SFEtailDep/) | Lower and upper tail dependence of four pairs of assets and fitted copulae (Table 17.2, Figure 17.5). |
| [SFEclaytonMC](SFEclaytonMC/) | Monte Carlo sample of the Clayton copula with uniform and normal margins (Figure 17.6). |
| [SFEtMC](SFEtMC/) | Monte Carlo sample of a three-dimensional t copula (Figure 17.7). |
| [SFEcopVaRindex](SFEcopVaRindex/) | Value at Risk of a portfolio of four country funds with six copulae and two types of margins (Table 17.3). |
| [SFEresDens](SFEresDens/) | Kernel density estimates of the GARCH residuals of ThyssenKrupp and Volkswagen (Figure 17.8). |
| [SFEstaticCop](SFEstaticCop/) | Static copulae for two German stocks: estimation, AIC and goodness of fit (Tables 17.4 and 17.5, Figure 17.9); data and copula functions of the chapter. |
| [SFEdynCop](SFEdynCop/) | Copula parameters and tail dependence in moving windows of 250 days (Figure 17.10). |
| [SFEVaRcopulaSIM2ptv](SFEVaRcopulaSIM2ptv/) | Backtest of the Value at Risk of two stocks with five time-varying copulae and two types of margins (Table 17.6, Figure 17.11). |
| [SFE3dim](SFE3dim/) | Scatterplots of the GARCH residuals of three German stocks and of their ranks (Figure 17.12). |
| [SFEVaRHAC](SFEVaRHAC/) | Backtest of the Value at Risk of three stocks with simple and hierarchical Gumbel copulae (Table 17.7, Figure 17.13). |

## Checking answers

`reproduce.py` stops with an error if a Quantlet no longer reproduces the properties the text relies on.
