# SFEAdfKpss

ADF and KPSS tests for log index values and log stock prices of the DAX, the FTSE 100 and 40 German and British stocks, 2016-2026 (Tables 11.5, 11.6).

Published in: Statistics of Financial Markets

Keywords: unit root test, augmented Dickey-Fuller test, KPSS test, stationarity, DAX, FTSE 100, real data, Python

Author: Daniel Traian Pele

## Input

observations.csv: daily adjusted closes (EODHD) of the DAX (GDAXI.INDX), the FTSE 100 (iShares Core FTSE 100 UCITS ETF, ISF.LSE, as stand-in for the index) and 20 large German (XETRA) and 20 large British (LSE) stocks, 1 December 2016 to 30 November 2026.

## Run

```
pip install -r requirements.txt
python SFEAdfKpss.py
```

## Output

- `SFEAdfKpss.csv`
