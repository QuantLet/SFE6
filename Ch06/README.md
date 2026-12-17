# Chapter 6 · Black-Scholes Option Pricing Model

Run `python reproduce.py` from this directory to regenerate the chapter figures, the numerical inputs used in LaTeX (`chapter_values.tex`) and the tables behind the examples. Each Quantlet folder contains its Metainfo.txt, executable Python script, requirements, CSV tables, market observations where it uses data, and a figure in PNG and PDF formats where the example has one. A single folder can be copied and run on its own. The verified environment used Python 3.13.9, NumPy 2.3.5 and Matplotlib 3.10.6.

Figures follow the Chapter 1 style: transparent background, frameless legend centered below the horizontal axis label, cobalt blue and vivid orange for the curves, magenta for observed market data.

## Data and conventions

The simulated figures and the Greek surfaces replace the fifth-edition figures; the seed 2026 is fixed. The real-data examples use the Chapter 1 Amazon call (EODHD AMZN.US closes and the Federal Reserve SVENY01 yield), daily S&P 500 closes and the VIX from [FRED](https://fred.stlouisfed.org/series/SP500), 30 December 2016 to 25 November 2026, daily EODHD bitcoin closes (BTC-USD.CC) from 1 January 2019, 5-minute BTCUSDT prices from the [Binance public market data API](https://data-api.binance.vision), 27 August to 25 November 2026, and a snapshot of all bitcoin options from the [Deribit public API](https://docs.deribit.com), 12 December 2026, 14:07 UTC.

The fifth edition printed a_5 = 0.00581551 in approximation c) of the normal cdf; SFENormalApprox uses 0.000581551, the value that reproduces the table. The hedging tables are now our own Monte Carlo study with 10 000 paths instead of the values quoted from Hull.

## Quantlets

| Quantlet folder | Example or result |
| --- | --- |
| [SFEbsprices](SFEbsprices/) | Black-Scholes call prices for several maturities and volatilities, Section 6.2 |
| [SFEbsbm](SFEbsbm/) | Black-Scholes value of the Chapter 1 Amazon call along the observed share price, Section 6.2 |
| [SFENormalApprox](SFENormalApprox/) | Four approximations of the normal cdf (Table 6.1), Section 6.2.1 |
| [SFEBSCopt1](SFEBSCopt1/) | Call prices under the four approximations (Table 6.2), Section 6.2.1 |
| [SFErangen1](SFErangen1/) | Linear congruential generator mod 11, Section 6.3.1 |
| [SFErangen2](SFErangen2/) | Linear congruential generator mod 2048, Section 6.3.1 |
| [SFErandu](SFErandu/) | RANDU triples on 15 planes, Section 6.3.1 |
| [SFEfibonacci](SFEfibonacci/) | Lagged Fibonacci generator, Section 6.3.2 |
| [SFEbmuller](SFEbmuller/) | Box-Muller method, Section 6.3.4 |
| [SFEBSCopt2](SFEBSCopt2/) | Value of the call sold by the bank, Section 6.4 |
| [SFEhedgeSim](SFEhedgeSim/) | Monte Carlo performance of stop-loss and delta hedging (Tables 6.4 and 6.5), Section 6.4 |
| [SFEdelta](SFEdelta/) | Delta surface, Section 6.4.1 |
| [SFEtheta](SFEtheta/) | Theta surface, Section 6.4.2 |
| [SFEgamma](SFEgamma/) | Gamma surface, Section 6.4.2 |
| [SFEvega](SFEvega/) | Vega surface, Section 6.4.3 |
| [SFEvolga](SFEvolga/) | Volga surface, Section 6.4.4 |
| [SFEvanna](SFEvanna/) | Vanna surface, Section 6.4.4 |
| [SFEweekendVol](SFEweekendVol/) | Weekend volatility of the S&P 500 and bitcoin, Section 6.4.5 |
| [SFEhistImpliedVol](SFEhistImpliedVol/) | VIX against historical S&P 500 volatility, Section 6.4.5 |
| [SFEVolSurfPlot](SFEVolSurfPlot/) | Implied volatility smiles of bitcoin options on Deribit, Section 6.4.5 |
| [SFErealizedVol](SFErealizedVol/) | Daily realised volatility of bitcoin from 5-minute returns, Section 6.4.6 |

## Checking answers

The reproduction script checks that the Black-Scholes premium of the Amazon call equals the Chapter 1 value of 23.62 USD, that approximations a), b) and c) of the normal cdf stay within their stated errors, that the generators show the lattices stated in the text (two lines, five lines, 15 planes), that delta hedging costs on average the Black-Scholes price and its risk falls with the rebalancing interval, and that the weekend variance of the S&P 500 is far below three one-day variances.
