# SFEcapvplot

Calibration of the abcd instantaneous volatility of the LIBOR market model to Black caplet volatilities of 13 August 2002 (Table 10.5, Figure 10.5).

Published in: Statistics of Financial Markets

Keywords: LIBOR market model, caplet, implied volatility, calibration, instantaneous volatility, abcd, Python

Author: Daniel Traian Pele

## Input

cap.txt: Black implied volatilities of LIBOR caplets with maturities 1 to 20 years, 13 August 2002 (QuantLet SFEcapvplot of the earlier editions).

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
