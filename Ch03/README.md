# Chapter 3 · Basic Concepts of Probability Theory

Run `python reproduce.py` from this directory to regenerate the chapter figures, the numerical inputs used in LaTeX (`chapter_values.tex`) and the tables behind the worked examples. Each QuantLet folder contains its Metainfo.txt, executable Python script, market observations, requirements, CSV tables and, where the chapter shows one, a figure in PNG and PDF formats. A single folder can be copied and run on its own. The saved snapshot supports an offline run. The verified environment used Python 3.13.9, NumPy 2.3.5 and Matplotlib 3.10.6.

Figures follow the Chapter 1 style: transparent background, frameless legend centered below the horizontal axis label, cobalt blue and vivid orange for the curves and magenta for observed values.

## Data and conventions

The Amazon examples keep the case of Chapters 1 and 2: inception on 27 August 2026, expiry on 25 November 2026, 90 calendar days later, unadjusted EODHD closes for AMZN.US, and the one-year continuously compounded US Treasury zero yield SVENY01 at inception. The volatility is the 60-return historical estimate of Chapter 1 (sample standard deviation, 252 trading days), and the price at expiry follows the lognormal law of the Black–Scholes model with drift equal to the interest rate. The binomial trees use the Cox–Ross–Rubinstein factors $u=e^{\sigma\sqrt{\Delta t}}$, $d=1/u$.

The return examples use daily S&P 500 closes from [FRED](https://fred.stlouisfed.org/series/SP500), 30 December 2016 to 25 November 2026 (daily log returns from 3 January 2017), and the Amazon closes of the case. Example 3.1 uses daily DAX closes (GDAXI.INDX) from EODHD, December 2005 to November 2026, retrieved on 7 December 2026. The bitcoin example uses daily EODHD closes of BTC-USD.CC from 1 January 2019 to 25 November 2026 (daily log returns from 2 January 2019); bitcoin trades every calendar day, so its volatility is annualized with 365 days. Exercise 3.4 uses the noon buying rates in New York for the euro and the pound ([DEXUSEU](https://fred.stlouisfed.org/series/DEXUSEU), [DEXUSUK](https://fred.stlouisfed.org/series/DEXUSUK)), 30 December 2016 to 23 November 2026. Monthly returns use the last close of each month. Moments use the estimators of Section 3.3, with divisor $n$. The EODHD closes of AMZN.US and BTC-USD.CC and the SVENY01 yield were retrieved on 30 November 2026, the FRED series SP500, DEXUSEU and DEXUSUK on 6 December 2026, and the DAX closes on 7 December 2026.

## QuantLets

| QuantLet folder | Example or result |
| --- | --- |
| [SFElognormal](SFElognormal/) | Lognormal distribution of the Amazon price at expiry, Section 3.1 |
| [SFEBinomial](SFEBinomial/) | Binomial distribution of up moves in a 90-step tree and its normal approximation |
| [SFEclt](SFEclt/) | Binomial call price converging to the Black–Scholes price |
| [SFEreturnMoments](SFEreturnMoments/) | Skewness and kurtosis of daily and monthly S&P 500 returns, Section 3.3 |
| [SFEbtcReturnMoments](SFEbtcReturnMoments/) | Skewness and kurtosis of daily bitcoin returns, Section 3.3 |
| [SFEcorr](SFEcorr/) | Covariance and correlation of Amazon and S&P 500 returns, Section 3.4 |
| [SFEsumm](SFEsumm/) | Volatility, skewness and kurtosis of monthly DAX returns, Example 3.1 |
| [SFEfxReturns](SFEfxReturns/) | Daily EUR/USD and GBP/USD returns, figure of Exercise 3.4 |

## Checking answers

The reproduction script checks that the lognormal density integrates to one and has the forward price as its mean, that the tree reproduces the forward price, that the binomial probabilities have mean $np$ and variance $np(1-p)$, that the one-step tree gives the Chapter 2 binary-model price USD 29.03 and that 500 steps come within five cents of the Black–Scholes price, that daily returns have a larger kurtosis than monthly returns, that bitcoin is more volatile than the S&P 500 and heavy-tailed, that monthly DAX returns have a kurtosis above 3, and that the variance of a sum equals the sum of the variances plus twice the covariance.
