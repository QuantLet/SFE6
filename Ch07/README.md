# Chapter 7 · Binomial Model for European Options

Run `python reproduce.py` from this directory to regenerate the chapter figures, the binomial trees behind the tables and the numerical inputs used in LaTeX (`chapter_values.tex`). Each Quantlet folder contains its Metainfo.txt, executable Python script, requirements, CSV tables, market observations where it uses data, and a figure in PNG and PDF formats where the example has one. A single folder can be copied and run on its own. The verified environment used Python 3.13.9, NumPy 2.3.5 and Matplotlib 3.10.6.

Figures follow the Chapter 1 style: transparent background, frameless legend centered below the horizontal axis label, cobalt blue and vivid orange for the curves, magenta for observed market data.

## Data and conventions

All trees use the parameters (7.2) of the Cox-Ross-Rubinstein approach, u = exp(sigma sqrt(dt)) and p = 1/2 + (b - sigma^2/2) sqrt(dt) / (2 sigma). The textbook examples (S0 = 230, K = 210, tau = 0.5, sigma = 0.25, r = 0.04545) reproduce Tables 7.1, 7.2 and 7.4 of the sixth edition (numbered as in the fifth edition, whose printed values they match to the last digit). Table 7.3 is the euro call, Table 7.5 the fixed-dividend tree; Figures 7.1, 7.2 and 7.3 are the convergence plot, the non-recombining tree scheme and the Pfizer example. The real-data examples run from 27 August to 25 November 2026, as in Chapter 1: the Amazon (AMZN.US) and bitcoin (BTC-USD.CC) calls of Chapter 1, a call on the euro (EURUSD.FOREX, Monday to Friday closes) with the one-year ECB AAA spot rate as foreign rate, and a call on Pfizer (PFE.US), which went ex-dividend on 6 November 2026 with a cash dividend of 0.43 USD. Market data come from EODHD; `../fetch_ch7.py` downloads the Pfizer and EUR/USD series. The domestic rate is the one-year Treasury zero yield SVENY01 of the Federal Reserve.

The fixed-dividend example of the fifth edition (its Table 7.5) placed its second dividend after maturity and printed call values for a put; SFEbitreeFDiv recomputes it with dividends of 1.00 at t* = 0.15 and 0.35 (Table 7.5 of the sixth edition).

## Quantlets

| Quantlet folder | Example or result |
| --- | --- |
| [SFEbitreeCDiv](SFEbitreeCDiv/) | Binomial trees without dividends (Table 7.1) and with a continuous dividend yield, call on the euro (Table 7.3), Section 7.1 |
| [SFEbinomConv](SFEbinomConv/) | Convergence to the Black-Scholes price (Table 7.2, Figure 7.1), Section 7.1 |
| [SFEbitreePDiv](SFEbitreePDiv/) | Dividend as a percentage of the stock price (Table 7.4), Section 7.2.1 |
| [SFEbitreeFDiv](SFEbitreeFDiv/) | Dividends as fixed amounts of money (Table 7.5, Figure 7.2), Section 7.2.2 |
| [SFEdivPfizer](SFEdivPfizer/) | Pfizer call around the ex-dividend date of 6 November 2026 (Figure 7.3), Section 7.2.2 |

## Checking answers

`reproduce.py` stops with an error if a Quantlet no longer reproduces a value quoted in the text: the textbook values of Tables 7.1, 7.2 and 7.4, the Chapter 1 premiums as Black-Scholes limits of the trees, and the equality of the fixed and percentage dividend trees for a European call.
