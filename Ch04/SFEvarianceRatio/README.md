<div style="margin: 0; padding: 0; text-align: center; border: none;">
<a href="https://quantlet.com" target="_blank" style="text-decoration: none; border: none;">
<img src="https://github.com/StefanGam/test-repo/blob/main/quantlet_design.png?raw=true" alt="Header Image" width="100%" style="margin: 0; padding: 0; display: block; border: none;" />
</a>
</div>

```
Name of QuantLet: SFEvarianceRatio

Published in: Statistics of Financial Markets

Description: Checks whether the variance of log prices grows linearly in time: variance ratios VR(k), k = 1 to 20, with the i.i.d. and the heteroskedasticity-consistent standard errors of Lo and MacKinlay (1988), and first-order autocorrelations of daily S&P 500 and bitcoin log returns and of their squares.

Keywords: variance ratio, random walk hypothesis, autocorrelation, S&P 500, bitcoin, Python

Author: Daniel Traian Pele

Date: 2026-12-10

Datafile: observations.csv

Input: SP500, BTC-USD.CC. Daily S&P 500 closes from FRED, 30 December 2016 to 25 November 2026, and daily EODHD bitcoin closes in USD, 1 January 2019 to 25 November 2026.

Data source: 
- https://fred.stlouisfed.org/series/SP500
- https://eodhd.com/financial-apis/api-for-historical-data-and-volumes

Code: SFEvarianceRatio.py

Output: 
- SFEvarianceRatio.csv
- SFEvarianceRatio_summary.csv
- SFEvarianceRatio.png
- SFEvarianceRatio.pdf

Example: Install requirements.txt and run python SFEvarianceRatio.py from this folder. The script uses the included observations and regenerates the listed outputs.

```
<div align="center">
<img src="https://raw.githubusercontent.com/QuantLet/SFE6/main/Ch04/SFEvarianceRatio/SFEvarianceRatio.png" alt="Image" />
</div>

