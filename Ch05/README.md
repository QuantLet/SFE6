# Chapter 5 · Stochastic Integrals and Differential Equations

Run `python reproduce.py` from this directory to regenerate the chapter figures, the numerical inputs used in LaTeX (`chapter_values.tex`) and the tables behind the examples. Each Quantlet folder contains its Metainfo.txt, executable Python script, requirements, CSV tables, market observations where it uses data, and a figure in PNG and PDF formats. A single folder can be copied and run on its own. The verified environment used Python 3.13.9, NumPy 2.3.5 and Matplotlib 3.10.6.

Figures follow the Chapter 1 style: transparent background, frameless legend centered below the horizontal axis label, cobalt blue and vivid orange for the curves, magenta for observed market data.

## Data and conventions

The simulated figures replace the fifth-edition figures; the seed 2026 is fixed, so every run draws the same paths. The fifth-edition lognormal figure omitted the factor 1/x of the change of variable; SFELogNormal draws the correct density. The real-data examples use daily S&P 500 closes from [FRED](https://fred.stlouisfed.org/series/SP500), 30 December 2016 to 25 November 2026, daily EODHD bitcoin closes (BTC-USD.CC), 1 January 2019 to 25 November 2026, the same data as Chapters 3 and 4, and the daily VIX from [FRED](https://fred.stlouisfed.org/series/VIXCLS) over the same period as the S&P 500.

## Quantlets

| Quantlet folder | Example or result |
| --- | --- |
| [SFEWienerProcess](SFEWienerProcess/) | Paths of a standard Wiener process, Section 5.1 |
| [SFEwienerdens](SFEwienerdens/) | Conditional probability P(a < W_t < b given W_s = x), Section 5.1 |
| [SFESimCIR](SFESimCIR/) | Path of a Cox-Ingersoll-Ross process, Section 5.3 |
| [SFEvixOU](SFEvixOU/) | Ornstein-Uhlenbeck and CIR dynamics fitted to the VIX, Section 5.3 |
| [SFEGBMProcess](SFEGBMProcess/) | Path of geometric Brownian motion with its mean and median, Section 5.4 |
| [SFELogNormal](SFELogNormal/) | Normal and lognormal densities, Section 5.4 |
| [SFEquadVariation](SFEquadVariation/) | Quadratic variation of the log S&P 500 from daily, weekly and monthly returns, Section 5.5 |
| [SFEitoDrift](SFEitoDrift/) | The Ito correction mu - sigma^2/2 on S&P 500 and bitcoin prices, Section 5.5 |

## Checking answers

The reproduction script checks that the simulated Wiener process has Var(W_1) close to 1 and Cov(W_1, W_0.5) close to 0.5, that the lognormal density peaks at exp(-1) with height 0.658, that the estimated gap between the drift and the median growth rate is within one percentage point of sigma^2/2 for the S&P 500 and bitcoin, and that the CIR fit to the VIX satisfies the Feller condition with a half-life below 60 trading days.
