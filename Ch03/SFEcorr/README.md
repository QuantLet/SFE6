<div style="margin: 0; padding: 0; text-align: center; border: none;">
<a href="https://quantlet.com" target="_blank" style="text-decoration: none; border: none;">
<img src="https://github.com/StefanGam/test-repo/blob/main/quantlet_design.png?raw=true" alt="Header Image" width="100%" style="margin: 0; padding: 0; display: block; border: none;" />
</a>
</div>

```
Name of QuantLet: SFEcorr

Published in: Statistics of Financial Markets

Description: Computes covariance, correlation and the variance of the sum of daily Amazon and S&P 500 log returns from May to November 2026.

Keywords: covariance, correlation, variance of a sum, beta, Python

Author: Daniel Traian Pele

Date: 2026-12-06

Datafile: observations.csv

Input: AMZN.US, SP500. EODHD unadjusted Amazon closes and FRED S&P 500 closes on common trading days.

Data source: 
- https://eodhd.com/financial-apis/api-for-historical-data-and-volumes
- https://fred.stlouisfed.org/series/SP500

Code: SFEcorr.py

Output: 
- SFEcorr.csv
- SFEcorr_summary.csv
- SFEcorr.png
- SFEcorr.pdf

Example: Install requirements.txt and run python SFEcorr.py from this folder. The script uses the included observations and regenerates the listed outputs.

```
<div align="center">
<img src="https://raw.githubusercontent.com/QuantLet/SFE6/main/Ch03/SFEcorr/SFEcorr.png" alt="Image" />
</div>

