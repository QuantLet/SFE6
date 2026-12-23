# Chapter 11 · Introduction: Definitions and Concepts

Run `python reproduce.py` from this directory to regenerate the chapter figures, the table bodies in `tables/` and the numbers used in LaTeX (`chapter_values.tex`). Each Quantlet folder contains its Metainfo.txt, executable Python script, requirements, CSV output, the observations where it uses data, and a figure in PNG and PDF formats where the example has one. A single folder can be copied and run on its own. The verified environment used Python 3.13.9, NumPy 2.3.5, SciPy 1.16.3, Matplotlib 3.10.6 and statsmodels 0.14.5; all simulations use the seed 2026.

## Data and conventions

- **Stocks and indices.** Daily dividend-adjusted closing prices from EODHD, 1 December 2016 to 30 November 2026: the DAX (GDAXI.INDX, a performance index), 20 large German stocks on XETRA and 20 large British stocks on the LSE, downloaded on 23 December 2026 with `QuantLets/fetch_ch11.py`. The stocks are large index members in 2026 with a complete price history over the ten years (Airbus, Rheinmetall, Shell, Glencore etc. replace delisted or merged companies of the fifth edition such as HBOS, BG Group and Linde AG).
- **FTSE 100.** EODHD no longer serves the index FTSE.INDX. The iShares Core FTSE 100 UCITS ETF (ISF.LSE) stands in for it; its adjusted price includes dividends, like the DAX. Its daily log returns correlate with the index returns at 0.9965 (2019-2026, annualised tracking difference 1.3%).
- **Dow Jones.** DJI.INDX (price index), used in Table 11.7 and the exercises.
- **Returns** are log returns of consecutive trading days of each exchange; skewness and kurtosis are moment estimators as in Chapter 3; BJ = n{S^2/6 + (Kurt-3)^2/24}.
- **Unit root tests.** ADF with a constant (and a trend), p = 0 and 4, MacKinnon (1996) critical values; KPSS with Bartlett lag windows T = 8 and 26, i.e. int{4(n/100)^{1/4}} and int{12(n/100)^{1/4}}.

The fifth edition's tables used 1998-2007 data that are not available; the ADF asterisks there used the critical value -1.95 of the regression without constant, although the regressions contained a constant. Table 11.4 (ADF Monte Carlo) was quoted from an unpublished manuscript (Friedmann, 1992) and is now simulated; the figures agree in pattern.

## Quantlets

| Quantlet folder | Example or result |
| --- | --- |
| [SFEtimewr](SFEtimewr/) | White noise, random walk and AR(1) paths (Figure 11.1), Section 11.1 |
| [SFEacfar1](SFEacfar1/) | ACF of AR(1) processes (Figure 11.2), Example 11.1 |
| [SFEReturns](SFEReturns/) | Stylised facts of 42 return series (Tables 11.1, 11.2; Figure 11.3), Section 11.2 |
| [SFEcir](SFEcir/) | Falling, humped and rising CIR term structures (Figure 11.4), Section 11.4.3 |
| [SFEadfSimu](SFEadfSimu/) | Size and power of the ADF test under MA(1) errors (Table 11.4), Section 11.6.1 |
| [SFEAdfKpss](SFEAdfKpss/) | ADF and KPSS tests for log prices (Tables 11.5, 11.6), Sections 11.6.1-11.6.2 |
| [SFEvarianceRatio](SFEvarianceRatio/) | Variance ratio test with robust statistic (Table 11.7), Section 11.6.3 |

## Checking answers

`reproduce.py` stops with an error if a Quantlet no longer reproduces the properties the text relies on: first order return autocorrelations below 0.1, significant autocorrelation of absolute returns for all 42 series, kurtosis above 5 and BJ above 9.21 everywhere, few ADF rejections and KPSS rejections in at least 160 of 168 cases, the size distortion and power loss of the ADF test with larger p, the three CIR curve shapes, no significant variance ratio for DAX and FTSE 100 and the gap between z and z* for the Dow Jones.
