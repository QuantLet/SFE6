# Chapter 16 · Value at Risk and Backtesting

Run `python reproduce.py` from this directory to regenerate the chapter figures, the table bodies in `tables/` and the numbers used in LaTeX (`chapter_values.tex`); it takes about 10 seconds. Each Quantlet folder contains its Metainfo.txt, executable Python script, pinned requirements and generated CSV/PDF/PNG outputs.

## Data and conventions

All data are in `SFEVaRbank/observations.csv`; the other Quantlets import the data and the RMA and EMA estimators from this folder, so keep the folders next to each other.

- **Bonds.** Zero-coupon yields of US Treasury bonds with 2, 5, 10 and 30 years to maturity (Guerkaynak, Sack and Wright, Federal Reserve Board), November 1985 to November 2026. The log return is minus the maturity times the change in the yield.
- **Stocks.** Adjusted closes of Allianz, BASF, Deutsche Telekom, SAP and Siemens, December 2016 to November 2026.
- **Bitcoin.** BTC/USDT from Binance at 16:00 UTC, January 2018 to November 2026.
- The exposures are constant and equal. Forecasts are one day ahead and use past data only. Seed 2026.
- Table 16.1 contains supervisory rules, Table 16.3 results of earlier editions that are not recomputed.

## Quantlets

| Quantlet folder | Example or result |
| --- | --- |
| [SFEVaRbank](SFEVaRbank/) | RMA and EMA forecasts of the Value at Risk of a bond portfolio, 1993-1995 and 2021-2023 (Figure 16.1). |
| [SFEVaRqqplot](SFEVaRqqplot/) | Normal QQ plots of the change in value of a bond portfolio divided by its VaR forecast, 1994 and 2022 (Figure 16.2). |
| [SFEVaRtimeplot2](SFEVaRtimeplot2/) | Time diagram of the losses beyond the 80% VaR of a bond portfolio, 2020-2023 (Figure 16.3). |
| [SFEVaResTest](SFEVaResTest/) | Test of the expected shortfall above a threshold for RMA and EMA forecasts (Table 16.4). |
| [SFEtrafficLight](SFEtrafficLight/) | Traffic light approach: exact probabilities of the zones and exceedances of a bond portfolio since 1987 (Table 16.2, Figure 16.4). |
| [SFEVaRmodels](SFEVaRmodels/) | Backtest of six models for Value at Risk and expected shortfall: bonds, stocks and bitcoin (Table 16.5, Figure 16.5). |

## Checking answers

`reproduce.py` stops with an error if a Quantlet no longer reproduces the properties the text relies on.
