<div style="margin: 0; padding: 0; text-align: center; border: none;">
<a href="https://quantlet.com" target="_blank" style="text-decoration: none; border: none;">
<img src="https://github.com/StefanGam/test-repo/blob/main/quantlet_design.png?raw=true" alt="Header Image" width="100%" style="margin: 0; padding: 0; display: block; border: none;" />
</a>
</div>

```
Name of QuantLet: SFEbinomConv

Published in: Statistics of Financial Markets

Description: Convergence of binomial call prices to the Black-Scholes price: the textbook call (Table 7.2) and the Amazon and bitcoin calls of Chapter 1, 27 August to 25 November 2026, for 1 to 300 time steps; odd and even numbers of steps approach the limit from different sides.

Keywords: binomial tree, convergence, Black-Scholes, Amazon, bitcoin, odd-even oscillation, real data, Python

Author: Daniel Traian Pele

Date: 2026-12-13

Input: observations.csv: daily closes of AMZN.US and BTC-USD.CC (EODHD) and the one-year Treasury zero yield SVENY01 (Federal Reserve) on 27 August 2026.

Code: SFEbinomConv.py

Output: 
- SFEbinomConv.csv
- SFEbinomConv_book.csv
- SFEbinomConv.pdf
- SFEbinomConv.png

Example: Install requirements.txt and run python SFEbinomConv.py from this folder. The script regenerates the listed outputs.

```
<div align="center">
<img src="https://raw.githubusercontent.com/QuantLet/SFE6/main/Ch07/SFEbinomConv/SFEbinomConv.png" alt="Image" />
</div>

