# SFEswapCurve

Discount factors, one-year forward rates, par swap rates and receiver swap values from the US Treasury zero curve on 27 August 2026 (Table 10.1).

Published in: Statistics of Financial Markets

Keywords: interest rate swap, swap rate, forward rate, discount factor, FRA, US Treasury, real data, Python

Author: Daniel Traian Pele

## Input

observations.csv: US Treasury zero-coupon yields SVENY of Gurkaynak, Sack and Wright (Federal Reserve, feds200628), continuously compounded, 27 August 2026.

## Run

```
pip install -r requirements.txt
python SFEswapCurve.py
```

## Output

- `SFEswapCurve.csv`
