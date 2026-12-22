# SFEdownAndOut

Two simulated asset paths with a knock-out barrier (Figure 9.2), and continuous against daily monitoring of the DAX turbo long with barrier 25 000: closed form, Monte Carlo and the Broadie-Glasserman-Kou continuity correction.

Published in: Statistics of Financial Markets

Keywords: barrier option, down-and-out call, discrete monitoring, continuity correction, Monte Carlo, DAX, Python

Author: Daniel Traian Pele

## Input

observations.csv: daily closes of the DAX performance index GDAXI.INDX (EODHD), May to November 2026, and the one-year ECB AAA spot rate on 27 August 2026 (ECB).

## Run

```
pip install -r requirements.txt
python SFEdownAndOut.py
```

## Output

- `SFEdownAndOut.csv`
- `SFEdownAndOut.pdf`
- `SFEdownAndOut.png`

![SFEdownAndOut](SFEdownAndOut.png)
