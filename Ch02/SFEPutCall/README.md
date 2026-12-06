<div style="margin: 0; padding: 0; text-align: center; border: none;">
<a href="https://quantlet.com" target="_blank" style="text-decoration: none; border: none;">
<img src="https://github.com/StefanGam/test-repo/blob/main/quantlet_design.png?raw=true" alt="Header Image" width="100%" style="margin: 0; padding: 0; display: block; border: none;" />
</a>
</div>

```
Name of QuantLet: SFEPutCall

Published in: Statistics of Financial Markets

Description: Checks put-call parity, the lower price bounds and convexity in the strike for 90-day European options on Amazon.

Keywords: put-call parity, arbitrage bounds, convexity, Python

Author: Daniel Traian Pele

Date: 2026-12-05

Datafile: observations.csv

Input: AMZN.US, SVENY01. EODHD unadjusted Amazon closes and the Federal Reserve one-year zero yield. Option premiums are Black-Scholes values with zero dividends, a 60-return historical volatility estimate, and actual/365 time to expiry.

Data source: 
- https://eodhd.com/financial-apis/api-for-historical-data-and-volumes
- https://www.federalreserve.gov/data/nominal-yield-curve.htm

Code: SFEPutCall.py

Output: 
- SFEPutCall.csv
- SFEPutCall_summary.csv
- SFEPutCall.png
- SFEPutCall.pdf

Example: Install requirements.txt and run python SFEPutCall.py from this folder. The script uses the included observations and regenerates the listed outputs.

```
<div align="center">
<img src="https://raw.githubusercontent.com/QuantLet/SFE6/main/Ch02/SFEPutCall/SFEPutCall.png" alt="Image" />
</div>

