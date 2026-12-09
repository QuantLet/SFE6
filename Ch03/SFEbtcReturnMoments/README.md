<div style="margin: 0; padding: 0; text-align: center; border: none;">
<a href="https://quantlet.com" target="_blank" style="text-decoration: none; border: none;">
<img src="https://github.com/StefanGam/test-repo/blob/main/quantlet_design.png?raw=true" alt="Header Image" width="100%" style="margin: 0; padding: 0; display: block; border: none;" />
</a>
</div>

```
Name of QuantLet: SFEbtcReturnMoments

Published in: Statistics of Financial Markets

Description: Estimates mean, volatility, skewness and kurtosis of daily bitcoin log returns from 2 January 2019 to 25 November 2026, counts returns beyond four standard deviations and compares the histogram with the normal density.

Keywords: skewness, kurtosis, heavy tails, bitcoin, cryptocurrency, Python

Author: Daniel Traian Pele

Date: 2026-12-09

Datafile: observations.csv

Input: BTC-USD.CC. Daily EODHD closes of bitcoin in USD; bitcoin trades every calendar day, so the volatility is annualized with 365 days.

Data source: 
- https://eodhd.com/financial-apis/api-for-historical-data-and-volumes

Code: SFEbtcReturnMoments.py

Output: 
- SFEbtcReturnMoments.csv
- SFEbtcReturnMoments_summary.csv
- SFEbtcReturnMoments.png
- SFEbtcReturnMoments.pdf

Example: Install requirements.txt and run python SFEbtcReturnMoments.py from this folder. The script uses the included observations and regenerates the listed outputs.

```
<div align="center">
<img src="https://raw.githubusercontent.com/QuantLet/SFE6/main/Ch03/SFEbtcReturnMoments/SFEbtcReturnMoments.png" alt="Image" />
</div>

