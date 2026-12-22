# Chapter 9 · Exotic Options

Run `python reproduce.py` from this directory to regenerate the chapter figures, the tables and the numerical inputs used in LaTeX (`chapter_values.tex`). Each Quantlet folder contains its Metainfo.txt, executable Python script, requirements, CSV tables, market observations where it uses data, and a figure in PNG and PDF formats where the example has one. A single folder can be copied and run on its own. The verified environment used Python 3.13.9, NumPy 2.3.5, SciPy 1.16.3 and Matplotlib 3.10.6; all Monte Carlo runs use the seed 2026.

Figures follow the Chapter 1 style: transparent background, frameless legend centered below the horizontal axis label, cobalt blue and vivid orange for the curves, magenta for observed market data.

## Data and conventions

The real-data examples run from 27 August to 25 November 2026, as in Chapters 1, 7 and 8. The underlying is the DAX (GDAXI.INDX, EODHD). The DAX is a performance index, dividends are reinvested, so the cost of carry is b = r. The rate r is the one-year ECB AAA spot rate on 27 August 2026 (2.67%); the volatility is computed from the 60 daily log returns before 27 August 2026 (12.85%). Certificate values use a ratio of 0.01 (one index point = 1 EUR, one certificate = 1% of an option). The basket example uses XETRA closes of SAP, Siemens and BASF; none of them went ex-dividend in the period.

The textbook compound option (Tables 9.1-9.3) is reproduced with r = 0.04545, the rate of Table 7.1, which the fifth edition did not state. The 2004 Sal. Oppenheim warrant screenshot (Figure 9.1 of the fifth edition) is replaced by the DAX turbo certificates; the hand-drawn barrier figure and the simulated maximum process are replaced by computed figures.

## Quantlets

| Quantlet folder | Example or result |
| --- | --- |
| [SFEcompoundTree](SFEcompoundTree/) | Call on a call in the binomial tree (Tables 9.1-9.3) and the Geske formula, Section 9.1 |
| [SFEdaxTurbo](SFEdaxTurbo/) | DAX turbo certificates (Figure 9.1, Table 9.4), Section 9.3 |
| [SFEdownAndOut](SFEdownAndOut/) | Knock-out paths (Figure 9.2), continuous against daily monitoring, Section 9.3 |
| [SFEdaxPathDependent](SFEdaxPathDependent/) | Asian, lookback, cliquet and chooser options on the DAX (Figure 9.3, Table 9.5), Sections 9.2, 9.4-9.6 |
| [SFEbasketDAX](SFEbasketDAX/) | Basket call on SAP, Siemens and BASF, Section 9.7 |

## Checking answers

`reproduce.py` stops with an error if a Quantlet no longer reproduces a value quoted in the text: the textbook values of Tables 9.1-9.3, the convergence of the tree to the Geske formula, the agreement of the barrier formulas with Monte Carlo, the knock-out dates, the ordering of continuous and daily monitoring, the corrected lookback formula, and the Levy approximation for the basket.

## Corrections

The lookback formula of Section 9.5 printed r + sigma^2/2 in y2 and y3; the correct term is r - sigma^2/2 (Goldman, Sosin and Gatto, 1979). For the DAX example the printed formula gives 8.23 EUR instead of 12.81 EUR, less than even the discretely monitored Monte Carlo value of 11.53 EUR.
