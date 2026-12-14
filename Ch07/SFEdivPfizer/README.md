<div style="margin: 0; padding: 0; text-align: center; border: none;">
<a href="https://quantlet.com" target="_blank" style="text-decoration: none; border: none;">
<img src="https://github.com/StefanGam/test-repo/blob/main/quantlet_design.png?raw=true" alt="Header Image" width="100%" style="margin: 0; padding: 0; display: block; border: none;" />
</a>
</div>

```
Name of QuantLet: SFEdivPfizer

Published in: Statistics of Financial Markets

Description: European call on Pfizer, 27 August to 25 November 2026, with the 0.43 USD dividend that went ex on 6 November 2026: 500-step binomial trees that ignore the dividend, treat it as a fixed amount or as a percentage of the price, and the call value along the observed share price.

Keywords: binomial tree, discrete dividend, ex-dividend date, Pfizer, European call, real data, Python

Author: Daniel Traian Pele

Date: 2026-12-13

Input: observations.csv: unadjusted and dividend-adjusted daily closes of PFE.US (EODHD) and the one-year Treasury zero yield SVENY01 (Federal Reserve) on 27 August 2026; PFE_dividends.csv: the 2026 dividends of PFE.US (EODHD).

Code: SFEdivPfizer.py

Output: 
- SFEdivPfizer.csv
- SFEdivPfizer.pdf
- SFEdivPfizer.png

Example: Install requirements.txt and run python SFEdivPfizer.py from this folder. The script regenerates the listed outputs.

```
<div align="center">
<img src="https://raw.githubusercontent.com/QuantLet/SFE6/main/Ch07/SFEdivPfizer/SFEdivPfizer.png" alt="Image" />
</div>

