<div style="margin: 0; padding: 0; text-align: center; border: none;">
<a href="https://quantlet.com" target="_blank" style="text-decoration: none; border: none;">
<img src="https://github.com/StefanGam/test-repo/blob/main/quantlet_design.png?raw=true" alt="Header Image" width="100%" style="margin: 0; padding: 0; display: block; border: none;" />
</a>
</div>

```
Name of QuantLet: SFElognormal

Published in: Statistics of Financial Markets

Description: Computes the lognormal distribution of the Amazon price at the 25 November 2026 expiry under the Black-Scholes model and compares it with a normal law with the same mean and variance.

Keywords: lognormal distribution, normal distribution, quantile, Python

Author: Daniel Traian Pele

Date: 2026-12-06

Datafile: observations.csv

Input: AMZN.US, SVENY01. EODHD unadjusted Amazon closes and the Federal Reserve one-year zero yield. Volatility is the 60-return historical estimate on 27 August 2026; time to expiry is actual/365.

Data source: 
- https://eodhd.com/financial-apis/api-for-historical-data-and-volumes
- https://www.federalreserve.gov/data/nominal-yield-curve.htm

Code: SFElognormal.py

Output: 
- SFElognormal.csv
- SFElognormal_summary.csv
- SFElognormal.png
- SFElognormal.pdf

Example: Install requirements.txt and run python SFElognormal.py from this folder. The script uses the included observations and regenerates the listed outputs.

```
<div align="center">
<img src="https://raw.githubusercontent.com/QuantLet/SFE6/main/Ch03/SFElognormal/SFElognormal.png" alt="Image" />
</div>

