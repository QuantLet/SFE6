# SFEcapvplot

Calibration of the abcd instantaneous volatility of the LIBOR market model to historical caplet volatilities from the US Treasury curve, 27 August 2025 to 27 August 2026 (Table 10.5, Figure 10.5).

Published in: Statistics of Financial Markets

Keywords: LIBOR market model, caplet, instantaneous volatility, historical volatility, forward rate, calibration, abcd, real data, Python

Author: Daniel Traian Pele

## Input

observations.csv: daily Svensson parameters BETA0-BETA3, TAU1, TAU2 of the Gurkaynak-Sack-Wright zero-coupon curve (Federal Reserve, feds200628), 27 August 2025 to 27 August 2026.

## Run

```
pip install -r requirements.txt
python SFEcapvplot.py
```

## Output

- `SFEcapvplot.csv`
- `SFEcapvplot.pdf`
- `SFEcapvplot.png`

![SFEcapvplot](SFEcapvplot.png)
