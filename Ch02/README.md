# Chapter 2 · Introduction to Option Management

Run `python reproduce.py` from this directory to regenerate the chapter figures, the numerical inputs used in LaTeX (`chapter_values.tex`) and the tables behind the worked examples. Each QuantLet folder contains its Metainfo.txt, executable Python script, market observations, requirements, CSV tables and, where the chapter shows one, a figure in PNG and PDF formats. A single folder can be copied and run on its own. The saved snapshot supports an offline run. The verified environment used Python 3.13.9, NumPy 2.3.5 and Matplotlib 3.10.6.

Figures follow the Chapter 1 style: transparent background, frameless legend centered below the horizontal axis label, cobalt blue and vivid orange for the curves and magenta for the observed closing price.

## Data and conventions

The chapter keeps the Chapter 1 case: inception on 27 August 2026, expiry on 25 November 2026, 90 calendar days later. The local `observations.csv` files contain the unadjusted daily closes for AMZN.US from May through expiry, the two EURUSD.FOREX closes, and the one-year continuously compounded zero-coupon yields at inception for the United States (SVENY01) and for the AAA-rated euro-area government curve (ECB.AAA.SR_1Y). The euro-area rate was retrieved from the ECB Data Portal on 5 December 2026. The other market snapshots were retrieved on 30 November 2026. [EODHD historical series](https://eodhd.com/financial-apis/api-for-historical-data-and-volumes) · [Federal Reserve nominal yield curve](https://www.federalreserve.gov/data/nominal-yield-curve.htm) · [ECB euro-area yield curves](https://data.ecb.europa.eu/data/datasets/YC)

Option conventions are those of Chapter 1. Strikes are illustrative; the middle strike USD 255 is the nearest USD 5 to the inception price and the wings lie USD 20 to either side. Premiums are Black–Scholes model values with zero dividends and a 60-return historical volatility (sample standard deviation, 252 trading days). Both one-year rates are held flat over the 90-day horizon, on an actual/365 basis. Because the premiums are model values, they satisfy every arbitrage relation of the chapter by construction; the QuantLets use them to show the size of each bound, not to test the market.

The bitcoin options are those of the Chapter 1 straddle: daily EODHD closes of BTC-USD.CC, strike USD 80 000 and a 60-return volatility annualized with 365 days, because bitcoin trades every calendar day.

The portfolio insurance case invests USD 100 000 in Amazon with a floor of USD 95 000 at expiry. The textbook case of Example 2.5 is recomputed with the original inputs.

## QuantLets

| QuantLet folder | Example or result |
| --- | --- |
| [SFEforwardCIP](SFEforwardCIP/) | Currency forward, Theorem 2.1 part 3, and value of the Chapter 1 forward |
| [SFEPutCall](SFEPutCall/) | Put–call parity, price bounds and convexity, Theorems 2.3–2.5 |
| [SFEbtcPutCall](SFEbtcPutCall/) | Put–call parity and forward price for the Chapter 1 bitcoin options |
| [SFEexerput](SFEexerput/) | Strike and size of the static insurance, Example 2.5 and Amazon |
| [SFEoptman](SFEoptman/) | Insured and uninsured Amazon portfolio, Figure 2.1 |
| [SFEbinaryOnePeriod](SFEbinaryOnePeriod/) | One-period binary model for the Amazon call |

## Checking answers

The reproduction script checks that the forward with delivery price equal to the forward price has zero value, that call minus put equals the value of the long forward for Amazon and for bitcoin, that model prices respect the lower bounds and are convex in the strike, that both insurance strategies cost the full capital and never end below the floor, and that the hedge portfolio and the martingale measure give the same binary-model price. The recomputed Example 2.5 gives K = 99.56 and n = 916.78 in case i and K = 96.42 and n = 926.54 in case ii; the tables [case i](SFEexerput/SFEexerput_case_i.csv) and [case ii](SFEexerput/SFEexerput_case_ii.csv) replace the rounded values printed in the fifth edition.
