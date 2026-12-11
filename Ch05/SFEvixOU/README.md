<div style="margin: 0; padding: 0; text-align: center; border: none;">
<a href="https://quantlet.com" target="_blank" style="text-decoration: none; border: none;">
<img src="https://github.com/StefanGam/test-repo/blob/main/quantlet_design.png?raw=true" alt="Header Image" width="100%" style="margin: 0; padding: 0; display: block; border: none;" />
</a>
</div>

```
Name of QuantLet: SFEvixOU

Published in: Statistics of Financial Markets

Description: Fits Ornstein-Uhlenbeck and Cox-Ingersoll-Ross dynamics to the daily VIX from 30 December 2016 to 25 November 2026, reports speed of mean reversion, long-run mean, half-life and the Feller condition, and compares the VIX with a simulated CIR path.

Keywords: Ornstein-Uhlenbeck, Cox-Ingersoll-Ross, mean reversion, VIX, implied volatility, Python

Author: Daniel Traian Pele

Date: 2026-12-11

Datafile: observations.csv

Input: VIXCLS. Daily CBOE Volatility Index closes from FRED; days without a value are dropped; dt = 1/252.

Data source: 
- https://fred.stlouisfed.org/series/VIXCLS

Code: SFEvixOU.py

Output: 
- SFEvixOU.csv
- SFEvixOU_summary.csv
- SFEvixOU.png
- SFEvixOU.pdf

Example: Install requirements.txt and run python SFEvixOU.py from this folder. The script uses the included observations and regenerates the listed outputs.

```
<div align="center">
<img src="https://raw.githubusercontent.com/QuantLet/SFE6/main/Ch05/SFEvixOU/SFEvixOU.png" alt="Image" />
</div>

