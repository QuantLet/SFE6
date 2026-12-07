<div style="margin: 0; padding: 0; text-align: center; border: none;">
<a href="https://quantlet.com" target="_blank" style="text-decoration: none; border: none;">
<img src="https://github.com/StefanGam/test-repo/blob/main/quantlet_design.png?raw=true" alt="Header Image" width="100%" style="margin: 0; padding: 0; display: block; border: none;" />
</a>
</div>

```
Name of QuantLet: SFEclt

Published in: Statistics of Financial Markets

Description: Illustrates the central limit theorem: the price of the 90-day Amazon call in an n-step binomial tree converges to the Black-Scholes price, and the standardised binomial distribution approaches the standard normal.

Keywords: central limit theorem, binomial tree, Black-Scholes, convergence, Python

Author: Daniel Traian Pele

Date: 2026-12-06

Datafile: observations.csv

Input: AMZN.US, SVENY01. EODHD unadjusted Amazon closes and the Federal Reserve one-year zero yield. Volatility is the 60-return historical estimate on 27 August 2026; time to expiry is actual/365.

Data source: 
- https://eodhd.com/financial-apis/api-for-historical-data-and-volumes
- https://www.federalreserve.gov/data/nominal-yield-curve.htm

Code: SFEclt.py

Output: 
- SFEclt.csv
- SFEclt_summary.csv
- SFEclt.png
- SFEclt.pdf

Example: Install requirements.txt and run python SFEclt.py from this folder. The script uses the included observations and regenerates the listed outputs.

```
<div align="center">
<img src="https://raw.githubusercontent.com/QuantLet/SFE6/main/Ch03/SFEclt/SFEclt.png" alt="Image" />
</div>

