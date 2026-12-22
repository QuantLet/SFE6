# Chapter 10 · Interest Rates and Interest Rate Derivatives

Run `python reproduce.py` from this directory to regenerate the chapter figures, the tables and the numerical inputs used in LaTeX (`chapter_values.tex`). Each Quantlet folder contains its Metainfo.txt, executable Python script, requirements, CSV tables, market observations where it uses data, and a figure in PNG and PDF formats where the example has one. A single folder can be copied and run on its own. The verified environment used Python 3.13.9, NumPy 2.3.5, SciPy 1.16.3 and Matplotlib 3.10.6; all simulations use the seed 2026.

Figures follow the Chapter 1 style: transparent background, frameless legend centered below the horizontal axis label, cobalt blue and vivid orange for model curves, magenta for observed market data.

## Data and conventions

- **Yield curve.** The US Treasury zero-coupon yields are those of Gurkaynak, Sack and Wright (2007), published daily by the Federal Reserve (series SVENY01-SVENY30, continuously compounded). The reference date is 27 August 2026, as in Chapters 1, 7, 8 and 9. For maturities that are not published (4, 6, 8 and 9 years) the yields are interpolated linearly.
- **Short rate.** The short rate is the 3-month Treasury bill secondary market rate DTB3 (Federal Reserve, via FRED), daily from 2 January 1998 to 30 November 2026, downloaded on 22 December 2026. The 21 quotes of 0.00% are set to 0.01%, the quotation step, because the CIR density is not defined at zero.
- **Caplet volatilities.** These are the quotes of 13 August 2002 from the QuantLet SFEcapvplot of the earlier editions (`cap.txt`). The fifth edition dated Figure 10.7 to 8 May 2012, but those data were not published.

The fifth edition's Table 10.2 (CIR estimates for 1998-2012: a = 0.111, b = 0.006, sigma = 0.088) and Figure 10.3 (simulated path with a = 0.221, b = 0.02, sigma = 0.055) could not be reproduced. The old 1998-2008 data give a negative b with the old code. Both are replaced by the 1998-2026 estimates.

## Quantlets

| Quantlet folder | Example or result |
| --- | --- |
| [SFEusycplot](SFEusycplot/) | US Treasury zero curves in 2021, 2023 and 2026 (Figure 10.1), Section 10.4 |
| [SFEswapCurve](SFEswapCurve/) | Discount factors, forward rates, swap rates and receiver swaps on 27 August 2026 (Table 10.1), Section 10.3 |
| [SFEcir](SFEcir/) | CIR term structure and check of the closed-form bond price (Figure 10.2), Section 10.5 |
| [SFECIRmle](SFECIRmle/) | Least squares and maximum likelihood estimation of the CIR model (Table 10.3), Section 10.6 |
| [SFEsimCIR](SFEsimCIR/) | Observed T-bill rate and simulated CIR paths (Figure 10.3), Section 10.6 |
| [SFEcirPricing](SFEcirPricing/) | CIR bond prices against the market curve (Table 10.4, Figure 10.4), Section 10.6 |
| [SFEcapvplot](SFEcapvplot/) | Calibration of the LMM instantaneous volatility to caplets (Table 10.5, Figure 10.5), Section 10.6 |

## Checking answers

`reproduce.py` stops with an error if a Quantlet no longer reproduces the properties the text relies on:

- the CIR closed form agrees with the numerical solution of the Riccati equations;
- the simulation uses the estimates of SFECIRmle, the Feller ratio exceeds one, and the standard error of a is large;
- the July 2023 curve is inverted;
- the one-year swap rate equals the one-year forward rate, the discount factors and forward rates are consistent, and every swap rate lies between the zero yield and the forward rate;
- the abcd parameters satisfy a + d > 0, c > 0 and d > 0, with all k_n between 0.97 and 1.03;
- the CIR yields lie below the market yields.

## Corrections

The CIR bond formula of the fifth edition printed exp{psi(T-t) - 1} instead of exp{psi(T-t)} - 1. The ordinary differential equations for A and B had the sigma^2 B^2/2 term in the wrong equation. The Overbeck-Ryden estimator of a lacked the logarithm.
