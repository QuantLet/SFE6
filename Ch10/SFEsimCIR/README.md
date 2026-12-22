# SFEsimCIR

Observed 3-month Treasury bill rate and three CIR paths simulated with the exact transition and the estimated parameters (Figure 10.3).

Published in: Statistics of Financial Markets

Keywords: CIR model, simulation, noncentral chi-square, Treasury bill, short rate, real data, Python

Author: Daniel Traian Pele

## Input

observations.csv: daily 3-month Treasury bill secondary market rate DTB3 (Federal Reserve, via FRED), 2 January 1998 to 30 November 2026.

## Run

```
pip install -r requirements.txt
python SFEsimCIR.py
```

## Output

- `SFEsimCIR.csv`
- `SFEsimCIR.pdf`
- `SFEsimCIR.png`

![SFEsimCIR](SFEsimCIR.png)
