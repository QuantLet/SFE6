# SFEbasketDAX

At-the-money basket call on SAP, Siemens and BASF, 27 August to 25 November 2026: Monte Carlo of the three-dimensional geometric Brownian motion, Levy (1992) moment matching and the sum of single-stock calls as upper bound.

Published in: Statistics of Financial Markets

Keywords: basket option, multivariate geometric Brownian motion, moment matching, Levy approximation, correlation, Monte Carlo, real data, Python

Author: Daniel Traian Pele

## Input

observations.csv: XETRA closes of SAP.XETRA, SIE.XETRA and BAS.XETRA (EODHD), May to November 2026, and the one-year ECB AAA spot rate on 27 August 2026 (ECB).

## Run

```
pip install -r requirements.txt
python SFEbasketDAX.py
```

## Output

- `SFEbasketDAX.csv`
