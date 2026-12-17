<div style="margin: 0; padding: 0; text-align: center; border: none;">
<a href="https://quantlet.com" target="_blank" style="text-decoration: none; border: none;">
<img src="https://github.com/StefanGam/test-repo/blob/main/quantlet_design.png?raw=true" alt="Header Image" width="100%" style="margin: 0; padding: 0; display: block; border: none;" />
</a>
</div>

```
Name of QuantLet: SFEgeomWalk

Published in: Statistics of Financial Markets

Description: Reads the 90-step Amazon tree of Chapter 3 as a geometric binomial random walk: the up probability that keeps the expected price constant, the risk-neutral probability and the median final price.

Keywords: geometric random walk, binomial tree, Amazon, Python

Author: Daniel Traian Pele

Date: 2026-12-10

Datafile: observations.csv

Input: AMZN.US, SVENY01. EODHD unadjusted Amazon closes and the Federal Reserve one-year zero yield on 27 August 2026; 60-return historical volatility, 252 trading days.

Data source: 
- https://eodhd.com/financial-apis/api-for-historical-data-and-volumes
- https://www.federalreserve.gov/data/nominal-yield-curve.htm

Code: SFEgeomWalk.py

Output: 
- SFEgeomWalk_summary.csv

Example: Install requirements.txt and run python SFEgeomWalk.py from this folder. The script uses the included observations and regenerates the listed outputs.

```
