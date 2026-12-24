# Chapter 15 · Non-Parametric and Flexible Time Series Estimators

Run `python reproduce.py` from this directory to regenerate the chapter figures, the table bodies in `tables/` and the numbers used in LaTeX (`chapter_values.tex`); it takes about 15 seconds. Each Quantlet folder contains its Metainfo.txt, executable Python script, pinned requirements, observations where needed, and generated CSV/PDF/PNG outputs.

## Data and conventions

- **Bitcoin.** BTC/USDT from Binance: hourly prices from January 2022 (SFEbtcHourly, SFEvolfunction) and daily prices at 16:00 UTC from January 2018 to November 2026 (SFEgarchM, SFEbtcCalls).
- **Bitcoin calls.** Public transaction history of Deribit, weekdays from September to November 2026, 15:00 to 17:00 UTC (not distributed because of the terms of Deribit; `SFEbtcCalls/download_trades.py` retrieves them, automatically if they are missing).
- **DAX.** Daily closes, December 2016 to November 2026. **EUR/USD.** Daily rates of FRED (DEXUSEU), same period.
- **Returns** are simple returns in percent, as in the option pricing model of Section 15.5. Kernel estimates use the quartic kernel. Seed 2026.
- Table 15.4 and the first two columns of Table 15.3 are results of Härdle and Hafner (2000) that are not recomputed.
- SFEbtcCalls uses the estimation code of SFEgarchM; keep both folders next to each other.

## Quantlets

| Quantlet folder | Example or result |
| --- | --- |
| [SFElpCompare](SFElpCompare/) | Bias and mean squared error of the direct and the residual-based local linear estimator of the conditional variance (Table 15.1). |
| [SFEbtcHourly](SFEbtcHourly/) | Hourly prices and returns of bitcoin, January 2022 to November 2026 (Figure 15.1). |
| [SFEvolfunction](SFEvolfunction/) | Local linear estimates of the conditional variance function of bitcoin and of the EUR/USD exchange rate (Figure 15.2). |
| [SFEdaxReturnDistribution](SFEdaxReturnDistribution/) | Kernel density of the daily DAX returns and of a normal distribution (Figure 15.3). |
| [SFENewsImpactCurve](SFENewsImpactCurve/) | Local linear estimates of the news impact curve of the DAX and of bitcoin (Figure 15.4). |
| [SFEgarchOptions](SFEgarchOptions/) | GARCH and TGARCH option prices against Black-Scholes prices in a simulation (Table 15.2, Figure 15.5). |
| [SFEgarchM](SFEgarchM/) | GARCH-M and TGARCH-M models for the daily returns of the DAX and of bitcoin (Table 15.3). |
| [SFEbtcCalls](SFEbtcCalls/) | Bitcoin calls: Black-Scholes, GARCH and TGARCH prices against transaction prices (Table 15.5, Figure 15.6). |

## Checking answers

`reproduce.py` stops with an error if a Quantlet no longer reproduces the properties the text relies on.
