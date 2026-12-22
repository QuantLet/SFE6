# SFEcirPricing

Zero-coupon bond prices and yields of the estimated CIR model on 27 August 2026 against the US Treasury zero curve (Table 10.4, Figure 10.4).

Published in: Statistics of Financial Markets

Keywords: CIR model, bond pricing, zero-coupon bond, yield curve, US Treasury, real data, Python

Author: Daniel Traian Pele

## Input

observations.csv: DTB3 on 27 August 2026 (FRED) and SVENY zero-coupon yields of that day (Federal Reserve).

## Run

```
pip install -r requirements.txt
python SFEcirPricing.py
```

## Output

- `SFEcirPricing.csv`
- `SFEcirPricing.pdf`
- `SFEcirPricing.png`

![SFEcirPricing](SFEcirPricing.png)
