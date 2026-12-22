# SFECIRmle

Conditional least squares and maximum likelihood estimation of the CIR model for the 3-month US Treasury bill rate, 1998-2026, with standard errors and the Feller ratio (Table 10.3).

Published in: Statistics of Financial Markets

Keywords: CIR model, maximum likelihood, noncentral chi-square, Bessel function, Treasury bill, short rate, real data, Python

Author: Daniel Traian Pele

## Input

observations.csv: daily 3-month Treasury bill secondary market rate DTB3 (Federal Reserve, via FRED), 2 January 1998 to 30 November 2026.

## Run

```
pip install -r requirements.txt
python SFECIRmle.py
```

## Output

- `SFECIRmle.csv`
