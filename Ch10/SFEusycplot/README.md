# SFEusycplot

Zero-coupon US Treasury yield curves on 4 January 2021, 3 July 2023 and 27 August 2026: steep, inverted and upward sloping (Figure 10.1).

Published in: Statistics of Financial Markets

Keywords: yield curve, term structure, zero-coupon bond, US Treasury, inverted curve, real data, Python

Author: Daniel Traian Pele

## Input

observations.csv: US Treasury zero-coupon yields SVENY of Gurkaynak, Sack and Wright (Federal Reserve, feds200628), continuously compounded, maturities 1 to 30 years on the three dates.

## Run

```
pip install -r requirements.txt
python SFEusycplot.py
```

## Output

- `SFEusycplot.csv`
- `SFEusycplot.pdf`
- `SFEusycplot.png`

![SFEusycplot](SFEusycplot.png)
