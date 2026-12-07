<div style="margin: 0; padding: 0; text-align: center; border: none;">
<a href="https://quantlet.com" target="_blank" style="text-decoration: none; border: none;">
<img src="https://github.com/StefanGam/test-repo/blob/main/quantlet_design.png?raw=true" alt="Header Image" width="100%" style="margin: 0; padding: 0; display: block; border: none;" />
</a>
</div>

```
Name of QuantLet: SFEBinomial

Published in: Statistics of Financial Markets

Description: Shows the binomial distribution of the number of up moves in a 90-step Cox-Ross-Rubinstein tree for Amazon and its normal approximation, with and without continuity correction.

Keywords: binomial distribution, normal approximation, binomial tree, Python

Author: Daniel Traian Pele

Date: 2026-12-06

Datafile: observations.csv

Input: AMZN.US, SVENY01. EODHD unadjusted Amazon closes and the Federal Reserve one-year zero yield. Volatility is the 60-return historical estimate on 27 August 2026; time to expiry is actual/365.

Data source: 
- https://eodhd.com/financial-apis/api-for-historical-data-and-volumes
- https://www.federalreserve.gov/data/nominal-yield-curve.htm

Code: SFEBinomial.py

Output: 
- SFEBinomial.csv
- SFEBinomial_summary.csv
- SFEBinomial.png
- SFEBinomial.pdf

Example: Install requirements.txt and run python SFEBinomial.py from this folder. The script uses the included observations and regenerates the listed outputs.

```
<div align="center">
<img src="https://raw.githubusercontent.com/QuantLet/SFE6/main/Ch03/SFEBinomial/SFEBinomial.png" alt="Image" />
</div>

