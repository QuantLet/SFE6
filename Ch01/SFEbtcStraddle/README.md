<div style="margin: 0; padding: 0; text-align: center; border: none;">
<a href="https://quantlet.com" target="_blank" style="text-decoration: none; border: none;">
<img src="https://github.com/StefanGam/test-repo/blob/main/quantlet_design.png?raw=true" alt="Header Image" width="100%" style="margin: 0; padding: 0; display: block; border: none;" />
</a>
</div>

```
Name of QuantLet: SFEbtcStraddle

Published in: Statistics of Financial Markets

Description: Long at-the-money straddle on one bitcoin from 2026-08-27 to 2026-11-25, priced like the Amazon straddle of Chapter 1. Computes Black-Scholes model premiums, the break-even prices, and the payoff and financed profit at the observed close.

Keywords: straddle, bitcoin, cryptocurrency, option premium, payoff, Python

Author: Daniel Traian Pele

Date: 2026-12-09

Datafile: observations.csv

Input: BTC-USD.CC, SVENY01. EODHD daily bitcoin closes and the Federal Reserve one-year zero yield on 2026-08-27. Strike rounded to the nearest USD 1000. Volatility from 60 daily log returns annualized with 365 days, since bitcoin trades every calendar day. Zero dividends, actual/365 time to expiry.

Data source: 
- https://eodhd.com/financial-apis/api-for-historical-data-and-volumes
- https://www.federalreserve.gov/data/nominal-yield-curve.htm

Code: SFEbtcStraddle.py

Output: 
- SFEbtcStraddle.csv
- SFEbtcStraddle_summary.csv
- SFEbtcStraddle.png
- SFEbtcStraddle.pdf

Example: Install requirements.txt and run python SFEbtcStraddle.py from this folder. The script uses the included observations and regenerates the listed outputs.

```
<div align="center">
<img src="https://raw.githubusercontent.com/QuantLet/SFE6/main/Ch01/SFEbtcStraddle/SFEbtcStraddle.png" alt="Image" />
</div>
