# SFEvarianceRatio

Variance ratio test of Lo and MacKinlay with the statistic for i.i.d. increments and the heteroscedasticity-robust statistic for the DAX, the FTSE 100 and the Dow Jones, 2016-2026 (Table 11.7).

Published in: Statistics of Financial Markets

Keywords: variance ratio test, random walk hypothesis, heteroscedasticity, DAX, FTSE 100, Dow Jones, real data, Python

Author: Daniel Traian Pele

## Input

observations.csv: daily adjusted closes (EODHD) of the DAX (GDAXI.INDX), the FTSE 100 (iShares ETF ISF.LSE) and the Dow Jones Industrial Average (DJI.INDX), 1 December 2016 to 30 November 2026.

## Run

```
pip install -r requirements.txt
python SFEvarianceRatio.py
```

## Output

- `SFEvarianceRatio.csv`
