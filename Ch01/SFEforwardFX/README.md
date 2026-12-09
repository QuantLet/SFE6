<div style="margin: 0; padding: 0; text-align: center; border: none;">
<a href="https://quantlet.com" target="_blank" style="text-decoration: none; border: none;">
<img src="https://github.com/StefanGam/test-repo/blob/main/quantlet_design.png?raw=true" alt="Header Image" width="100%" style="margin: 0; padding: 0; display: block; border: none;" />
</a>
</div>

```
Name of QuantLet: SFEforwardFX

Published in: Statistics of Financial Markets

Description: Computes long and short settlements in USD for a forward on EUR 1 million, using two observed euro closes and an illustrative delivery rate of 1.17 USD per EUR. Also closes out the long forward on 2026-10-09 at the covered-interest-parity forward price and reports the upfront payment for an offset at the original rate.

Keywords: FX, forward contract, settlement, Python

Author: Daniel Traian Pele

Date: 2026-12-08

Datafile: observations.csv

Input: EURUSD.FOREX. Two EODHD closes in USD per EUR on 2026-08-27 and 2026-11-25. DEXUSEU (FRED H.10 noon buying rate), SVENY01 (Federal Reserve) and ECB.AAA.SR_1Y (ECB) on 2026-10-09.

Data source: 
- https://eodhd.com/financial-apis/api-for-historical-data-and-volumes
- https://fred.stlouisfed.org/series/DEXUSEU
- https://www.federalreserve.gov/data/nominal-yield-curve.htm
- https://data.ecb.europa.eu/data/datasets/YC

Code: SFEforwardFX.py

Output: 
- SFEforwardFX.csv
- SFEforwardFX_closeout.csv
- SFEforwardFX_invoice.csv
- SFEforwardFX.png
- SFEforwardFX.pdf
- SFEforwardFXScheme.png
- SFEforwardFXScheme.pdf

Example: Install requirements.txt and run python SFEforwardFX.py from this folder. The script uses the included observations and regenerates the listed outputs.

```
<div align="center">
<img src="https://raw.githubusercontent.com/QuantLet/SFE6/main/Ch01/SFEforwardFX/SFEforwardFX.png" alt="Image" />
</div>

<div align="center">
<img src="https://raw.githubusercontent.com/QuantLet/SFE6/main/Ch01/SFEforwardFX/SFEforwardFXScheme.png" alt="Image" />
</div>

