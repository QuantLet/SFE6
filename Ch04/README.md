# Chapter 4 · Stochastic Processes in Discrete Time

Run `python reproduce.py` from this directory to regenerate the chapter figures, the numerical inputs used in LaTeX (`chapter_values.tex`) and the tables behind the examples. Each QuantLet folder contains its Metainfo.txt, executable Python script, requirements, CSV tables, market observations where it uses data, and, where the chapter shows one, a figure in PNG and PDF formats. A single folder can be copied and run on its own. The verified environment used Python 3.13.9, NumPy 2.3.5 and Matplotlib 3.10.6.

Figures follow the Chapter 1 style: transparent background, frameless legend centered below the horizontal axis label, cobalt blue and vivid orange for the curves.

## Data and conventions

The simulated figures of Sections 4.1 and 4.2 replace the fifth-edition figures; the seed 2026 is fixed, so every run draws the same paths. The return examples use daily S&P 500 closes from [FRED](https://fred.stlouisfed.org/series/SP500), 30 December 2016 to 25 November 2026, and daily EODHD bitcoin closes (BTC-USD.CC), 1 January 2019 to 25 November 2026, the same data as Chapter 3. The geometric random walk uses the Amazon case of Chapters 1 to 3: inception on 27 August 2026, 90 daily steps to 25 November 2026, the 60-return historical volatility and the Federal Reserve one-year zero yield SVENY01 ([Federal Reserve](https://www.federalreserve.gov/data/nominal-yield-curve.htm)).

## QuantLets

| QuantLet folder | Example or result |
| --- | --- |
| [SFEBinomp](SFEBinomp/) | Paths of ordinary random walks with p = 0.5, 0.4 and 0.6, Section 4.1 |
| [SFEbinomv](SFEbinomv/) | Normal approximation of the symmetric random walk after 100 steps |
| [SFEupDownWalk](SFEupDownWalk/) | Up days minus down days of the S&P 500 and bitcoin as a random walk |
| [SFETrinomp](SFETrinomp/) | Paths of a trinomial process, Section 4.2 |
| [SFEvarianceRatio](SFEvarianceRatio/) | Variance ratios and autocorrelations of S&P 500 and bitcoin returns, Section 4.3 |
| [SFEgeomWalk](SFEgeomWalk/) | The Amazon tree of Chapter 3 as a geometric random walk, Section 4.4 |

## Checking answers

The reproduction script checks that the symmetric walk has standard deviation 10 after 100 steps, that the trinomial increment with p = q = 0.25 has variance 0.5, that the normal law fits the centre of the binomial distribution but overstates the probability of the extreme value x = 100 by more than ten log units, and that the up probability 1/(u+1) that keeps the expected price constant lies below the risk-neutral probability of Chapter 3.
