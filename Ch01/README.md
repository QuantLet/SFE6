# Chapter 1 · Derivatives

Run `python reproduce.py` from this directory to regenerate the chapter figures, the numerical inputs used in LaTeX, and the chapter-wide answer table. Each QuantLet folder contains its Metainfo.txt, executable Python script, market observations, requirements, CSV tables and figures in PNG and PDF formats. A single folder can be copied and run on its own. The saved snapshot supports an offline run. The verified environment used Python 3.13.9, NumPy 2.3.5 and Matplotlib 3.10.6.

All figures use a transparent background in PNG and PDF, with a frameless legend centered below the horizontal axis label. Cobalt blue and vivid orange distinguish the curves. Magenta points mark the observed closing price.

## Data and conventions

The case opens on 27 August 2026 and expires on 25 November 2026, 90 calendar days later. The local `observations.csv` files supply the inputs required by each calculation. Across the chapter they contain the unadjusted daily closes for AMZN.US from May through expiry, the daily BTC-USD.CC closes from June through expiry, the two EURUSD.FOREX closes used for the forward, and the one-year continuously compounded US Treasury zero-coupon yield at inception. The stock prices are USD per share and the exchange rate is USD per EUR. SVENY01 is expressed in annual percentage points. The market and yield snapshots were retrieved on 30 November 2026. [EODHD historical series](https://eodhd.com/financial-apis/api-for-historical-data-and-volumes) · [Federal Reserve nominal yield curve and CSV](https://www.federalreserve.gov/data/nominal-yield-curve.htm)

The forward delivery rate of 1.17 is the inception spot rounded to two decimals for this contract illustration. The close-out on 9 October 2026 uses the FRED H.10 noon buying rate (DEXUSEU), SVENY01 and the ECB one-year AAA spot rate on that date, held flat for the remaining 47 days. Option strikes are illustrative. The Amazon call and straddle use a single strike, the nearest USD 5 to the inception stock price (USD 255). The bitcoin straddle uses the nearest USD 1 000 to the inception bitcoin price (USD 80 000). The reproduction script also checks the payoff identities USD 20 below and above the strike. European option premiums are Black–Scholes model values under zero dividends. Volatility uses the 60 daily close-to-close log returns ending at inception, with sample standard deviation and 252 trading days per year (365 calendar days for bitcoin, which trades every day). The one-year Treasury zero rate is held flat for the 90-day horizon, measured on an actual/365 basis. Prices and profits are shown per share. The QuantLets carry the net initial cost to expiry before computing profit and retain full precision until display.

## QuantLets

| QuantLet folder | Example or exercise |
| --- | --- |
| [SFEforwardFX](SFEforwardFX/) | Long and short euro forward, Figure 1.1; close-out on 9 October 2026 |
| [SFEshortCall](SFEshortCall/) | Call writer's payoff and profit, Figures 1.2 and 1.3 |
| [SFSbottomstraddle](SFSbottomstraddle/) | Long straddle, Figure 1.4 |
| [SFEbtcStraddle](SFEbtcStraddle/) | Long at-the-money straddle on one bitcoin, same dates and rate |
| [SFEcompounding](SFEcompounding/) | Deposit growth under equivalent compounding conventions |

The original long-straddle implementation is available in the [QuantLet/SFS collection](https://github.com/QuantLet/SFS/tree/cdfe4f164dbeaa776e8cef237b9d3e5433d0cb5c). Each strategy script defines its position, prices the legs and calculates the payoff using its local snapshot.

## Checking answers

[Strategy answers](strategy_answers.csv) gives the initial cost, gross terminal payoff and terminal profit for each position. Each strategy has a leg-level cost table and a payoff grid. At USD 244.43, the long straddle pays USD 10.57 and loses USD 33.30 after carrying the initial premiums to expiry. The reproduction script checks the short-call and long-straddle payoff identities below, at, and above the strikes, verifies put–call parity and checks equivalent compounding rates. The [forward settlement](SFEforwardFX/SFEforwardFX.csv) gives the two sides in USD for EUR 1 million.
