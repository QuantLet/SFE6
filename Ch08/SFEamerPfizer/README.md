<div style="margin: 0; padding: 0; text-align: center; border: none;">
<a href="https://quantlet.com" target="_blank" style="text-decoration: none; border: none;">
<img src="https://github.com/StefanGam/test-repo/blob/main/quantlet_design.png?raw=true" alt="Header Image" width="100%" style="margin: 0; padding: 0; display: block; border: none;" />
</a>
</div>

```
Name of QuantLet: SFEamerPfizer

Published in: Statistics of Financial Markets

Description: European and American call and put on Pfizer, 27 August to 25 November 2026, with the 0.43 USD dividend that went ex on 6 November 2026, as a fixed amount or a percentage of the price (Table 8.5); bounds of Theorem 8.2 and the critical price for early exercise of the call on 5 November 2026.

Keywords: American call, discrete dividend, early exercise, put-call parity, Pfizer, trinomial tree, real data, Python

Author: Daniel Traian Pele

Date: 2026-12-22

Input: observations.csv: unadjusted and dividend-adjusted daily closes of PFE.US (EODHD) and the one-year Treasury zero yield SVENY01 (Federal Reserve) on 27 August 2026; PFE_dividends.csv: the 2026 dividends of PFE.US (EODHD).

Code: SFEamerPfizer.py

Output: 
- SFEamerPfizer.csv

Example: Install requirements.txt and run python SFEamerPfizer.py from this folder. The script regenerates the listed outputs.
```
