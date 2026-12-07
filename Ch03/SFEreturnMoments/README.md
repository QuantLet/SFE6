<div style="margin: 0; padding: 0; text-align: center; border: none;">
<a href="https://quantlet.com" target="_blank" style="text-decoration: none; border: none;">
<img src="https://github.com/StefanGam/test-repo/blob/main/quantlet_design.png?raw=true" alt="Header Image" width="100%" style="margin: 0; padding: 0; display: block; border: none;" />
</a>
</div>

```
Name of QuantLet: SFEreturnMoments

Published in: Statistics of Financial Markets

Description: Estimates mean, volatility, skewness and kurtosis of daily and monthly S&P 500 log returns from January 2017 to November 2026 and compares the daily histogram with the normal density.

Keywords: skewness, kurtosis, heavy tails, S&P 500, Python

Author: Daniel Traian Pele

Date: 2026-12-06

Datafile: observations.csv

Input: SP500. Daily S&P 500 closes from FRED, Federal Reserve Bank of St. Louis; monthly returns use the last close of each month.

Data source: 
- https://fred.stlouisfed.org/series/SP500

Code: SFEreturnMoments.py

Output: 
- SFEreturnMoments.csv
- SFEreturnMoments_summary.csv
- SFEreturnMoments.png
- SFEreturnMoments.pdf

Example: Install requirements.txt and run python SFEreturnMoments.py from this folder. The script uses the included observations and regenerates the listed outputs.

```
<div align="center">
<img src="https://raw.githubusercontent.com/QuantLet/SFE6/main/Ch03/SFEreturnMoments/SFEreturnMoments.png" alt="Image" />
</div>

