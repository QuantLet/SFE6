<div style="margin: 0; padding: 0; text-align: center; border: none;">
<a href="https://quantlet.com" target="_blank" style="text-decoration: none; border: none;">
<img src="https://github.com/StefanGam/test-repo/blob/main/quantlet_design.png?raw=true" alt="Header Image" width="100%" style="margin: 0; padding: 0; display: block; border: none;" />
</a>
</div>

```
Name of QuantLet: SFEforwardCIP

Published in: Statistics of Financial Markets

Description: Prices a 90-day EUR/USD forward by covered interest parity and values the Chapter 1 forward with delivery rate 1.17 USD per EUR at inception.

Keywords: covered interest parity, forward price, FX, Python

Author: Daniel Traian Pele

Date: 2026-12-05

Datafile: observations.csv

Input: EURUSD.FOREX, SVENY01, ECB.AAA.SR_1Y. EODHD closes in USD per EUR, the Federal Reserve one-year zero yield and the ECB AAA euro-area one-year spot rate, both continuously compounded.

Data source: 
- https://eodhd.com/financial-apis/api-for-historical-data-and-volumes
- https://www.federalreserve.gov/data/nominal-yield-curve.htm
- https://data.ecb.europa.eu/data/datasets/YC

Code: SFEforwardCIP.py

Output: 
- SFEforwardCIP.csv
- SFEforwardCIP.png
- SFEforwardCIP.pdf

Example: Install requirements.txt and run python SFEforwardCIP.py from this folder. The script uses the included observations and regenerates the listed outputs.

```
<div align="center">
<img src="https://raw.githubusercontent.com/QuantLet/SFE6/main/Ch02/SFEforwardCIP/SFEforwardCIP.png" alt="Image" />
</div>

