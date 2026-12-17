<div style="margin: 0; padding: 0; text-align: center; border: none;">
<a href="https://quantlet.com" target="_blank" style="text-decoration: none; border: none;">
<img src="https://github.com/StefanGam/test-repo/blob/main/quantlet_design.png?raw=true" alt="Header Image" width="100%" style="margin: 0; padding: 0; display: block; border: none;" />
</a>
</div>

```
Name of QuantLet: SFEbitreeCDiv

Published in: Statistics of Financial Markets

Description: Cox-Ross-Rubinstein trees for European calls: the textbook call without dividends (S0 = 230, K = 210, five steps, Table 7.1) and a call on one euro priced in US dollars from 27 August to 25 November 2026, with the one-year ECB AAA rate as continuous dividend yield (Table 7.3).

Keywords: binomial tree, Cox-Ross-Rubinstein, European call, continuous dividend, currency option, EUR/USD, real data, Python

Author: Daniel Traian Pele

Date: 2026-12-13

Input: observations.csv: EURUSD.FOREX daily closes (EODHD), the one-year Treasury zero yield SVENY01 (Federal Reserve) and the one-year ECB AAA spot rate on 27 August 2026.

Code: SFEbitreeCDiv.py

Output: 
- SFEbitreeCDiv_nodividend.csv
- SFEbitreeCDiv_eurusd.csv

Example: Install requirements.txt and run python SFEbitreeCDiv.py from this folder. The script regenerates the listed outputs.

```
