# SFEdaxPathDependent

Asian (fixed and average strike, geometric control variate), lookback (continuous and daily monitoring), cliquet and chooser options on the DAX bought at the money on 27 August 2026 and expiring on 25 November 2026; observed payoffs and Figure 9.3 with the running average and maximum (Table 9.5).

Published in: Statistics of Financial Markets

Keywords: Asian option, lookback option, cliquet option, chooser option, control variate, Monte Carlo, DAX, real data, Python

Author: Daniel Traian Pele

## Input

observations.csv: daily closes of the DAX performance index GDAXI.INDX (EODHD), May to November 2026, and the one-year ECB AAA spot rate on 27 August 2026 (ECB).

## Run

```
pip install -r requirements.txt
python SFEdaxPathDependent.py
```

## Output

- `SFEdaxPathDependent.csv`
- `SFEdaxPathDependent.pdf`
- `SFEdaxPathDependent.png`

![SFEdaxPathDependent](SFEdaxPathDependent.png)
