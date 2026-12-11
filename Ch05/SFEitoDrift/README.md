<div style="margin: 0; padding: 0; text-align: center; border: none;">
<a href="https://quantlet.com" target="_blank" style="text-decoration: none; border: none;">
<img src="https://github.com/StefanGam/test-repo/blob/main/quantlet_design.png?raw=true" alt="Header Image" width="100%" style="margin: 0; padding: 0; display: block; border: none;" />
</a>
</div>

```
Name of QuantLet: SFEitoDrift

Published in: Statistics of Financial Markets

Description: Estimates the drift mu, the median growth rate mu - sigma^2/2 and the volatility of the S&P 500 (30 December 2016 to 25 November 2026) and of bitcoin (1 January 2019 to 25 November 2026) and plots log prices against both growth lines.

Keywords: Ito's lemma, geometric Brownian motion, volatility drag, bitcoin, S&P 500, Python

Author: Daniel Traian Pele

Date: 2026-12-11

Datafile: observations.csv

Input: SP500, BTC-USD.CC. Daily S&P 500 closes from FRED and daily EODHD bitcoin closes in USD; 252 trading days a year for the S&P 500, 365 days for bitcoin.

Data source: 
- https://fred.stlouisfed.org/series/SP500
- https://eodhd.com/financial-apis/api-for-historical-data-and-volumes

Code: SFEitoDrift.py

Output: 
- SFEitoDrift_summary.csv
- SFEitoDrift.png
- SFEitoDrift.pdf

Example: Install requirements.txt and run python SFEitoDrift.py from this folder. The script uses the included observations and regenerates the listed outputs.

```
<div align="center">
<img src="https://raw.githubusercontent.com/QuantLet/SFE6/main/Ch05/SFEitoDrift/SFEitoDrift.png" alt="Image" />
</div>

