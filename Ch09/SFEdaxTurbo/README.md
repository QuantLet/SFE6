# SFEdaxTurbo

Four DAX turbo certificates (down-and-out calls and up-and-out puts with barrier = strike, ratio 0.01), 27 August to 25 November 2026: closed-form values, Monte Carlo check with exact barrier crossing, knock-out along the observed path (Figure 9.1, Table 9.4).

Published in: Statistics of Financial Markets

Keywords: barrier option, knock-out, turbo certificate, down-and-out call, up-and-out put, DAX, Monte Carlo, real data, Python

Author: Daniel Traian Pele

## Input

observations.csv: daily closes of the DAX performance index GDAXI.INDX (EODHD), May to November 2026, and the one-year ECB AAA spot rate on 27 August 2026 (ECB).

## Run

```
pip install -r requirements.txt
python SFEdaxTurbo.py
```

## Output

- `SFEdaxTurbo.csv`
- `SFEdaxTurbo.pdf`
- `SFEdaxTurbo.png`

![SFEdaxTurbo](SFEdaxTurbo.png)
