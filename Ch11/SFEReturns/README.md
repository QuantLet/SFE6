# SFEReturns

Stylised facts of daily log returns of the DAX, the FTSE 100 and 40 German and British stocks, 2016-2026: first order autocorrelations of returns, squared and absolute returns, skewness, kurtosis, Bera-Jarque statistic (Tables 11.1, 11.2) and ACF of returns and absolute returns (Figure 11.3).

Published in: Statistics of Financial Markets

Keywords: stylised facts, autocorrelation, volatility clustering, kurtosis, Jarque-Bera test, DAX, FTSE 100, real data, Python

Author: Daniel Traian Pele

## Input

observations.csv: daily adjusted closes (EODHD) of the DAX (GDAXI.INDX), the FTSE 100 (iShares Core FTSE 100 UCITS ETF, ISF.LSE, as stand-in for the index) and 20 large German (XETRA) and 20 large British (LSE) stocks, 1 December 2016 to 30 November 2026.

## Run

```
pip install -r requirements.txt
python SFEReturns.py
```

## Output

- `SFEReturns.csv`
- `SFEReturns.pdf`
- `SFEReturns.png`

![SFEReturns](SFEReturns.png)
