<div style="margin: 0; padding: 0; text-align: center; border: none;">
<a href="https://quantlet.com" target="_blank" style="text-decoration: none; border: none;">
<img src="https://github.com/StefanGam/test-repo/blob/main/quantlet_design.png?raw=true" alt="Header Image" width="100%" style="margin: 0; padding: 0; display: block; border: none;" />
</a>
</div>

```
Name of QuantLet: SFEbtcPutCall

Published in: Statistics of Financial Markets

Description: Checks put-call parity and computes the forward price for the 90-day European options on bitcoin of Chapter 1, written on 27 August 2026 and expiring on 25 November 2026.

Keywords: put-call parity, forward price, bitcoin, cryptocurrency, Python

Author: Daniel Traian Pele

Date: 2026-12-09

Datafile: observations.csv

Input: BTC-USD.CC, SVENY01. EODHD daily closes of bitcoin in USD and the Federal Reserve one-year zero yield. Option premiums are Black-Scholes values with zero dividends, a 60-return historical volatility annualized with 365 days, and actual/365 time to expiry.

Data source: 
- https://eodhd.com/financial-apis/api-for-historical-data-and-volumes
- https://www.federalreserve.gov/data/nominal-yield-curve.htm

Code: SFEbtcPutCall.py

Output: 
- SFEbtcPutCall_summary.csv

Example: Install requirements.txt and run python SFEbtcPutCall.py from this folder. The script uses the included observations and regenerates the listed outputs.

```
