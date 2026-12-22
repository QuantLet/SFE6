<div style="margin: 0; padding: 0; text-align: center; border: none;">
<a href="https://quantlet.com" target="_blank" style="text-decoration: none; border: none;">
<img src="https://github.com/StefanGam/test-repo/blob/main/quantlet_design.png?raw=true" alt="Header Image" width="100%" style="margin: 0; padding: 0; display: block; border: none;" />
</a>
</div>

```
Name of QuantLet: SFEamerEuro

Published in: Statistics of Financial Markets

Description: European and American call and put on the euro, 27 August to 25 November 2026 (b = r - d < r): option values, critical prices, bounds of Theorem 8.2, and the day on which the American put is exercised along the observed EUR/USD rate.

Keywords: American option, currency option, cost of carry, early exercise, EUR/USD, trinomial tree, real data, Python

Author: Daniel Traian Pele

Date: 2026-12-22

Input: observations.csv: Monday to Friday closes of EURUSD.FOREX (EODHD), the one-year Treasury zero yield SVENY01 (Federal Reserve) and the one-year ECB AAA spot rate on 27 August 2026.

Code: SFEamerEuro.py

Output: 
- SFEamerEuro.csv

Example: Install requirements.txt and run python SFEamerEuro.py from this folder. The script regenerates the listed outputs.
```
