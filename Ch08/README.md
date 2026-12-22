# Chapter 8 · American Options

Run `python reproduce.py` from this directory to regenerate the chapter figures, the trinomial trees behind the tables and the numerical inputs used in LaTeX (`chapter_values.tex`). Each Quantlet folder contains its Metainfo.txt, executable Python script, requirements, CSV tables, market observations where it uses data, and a figure in PNG and PDF formats where the example has one. A single folder can be copied and run on its own. The verified environment used Python 3.13.9, NumPy 2.3.5 and Matplotlib 3.10.6.

Figures follow the Chapter 1 style: transparent background, frameless legend centered below the horizontal axis label, cobalt blue and vivid orange for the curves, magenta for observed market data.

## Data and conventions

All trees are the trinomial model a.) of Section 8.2: one trinomial step is two steps of the Cox-Ross-Rubinstein tree of Chapter 7, u = exp(sigma sqrt(dt/2)) and p = 1/2 + (b - sigma^2/2) sqrt(dt/2) / (2 sigma), with p1 = p^2, p2 = 2p(1-p), p3 = (1-p)^2. Critical prices S* (call) and S** (put) are found by bisection: the price at which the American option starts to equal its intrinsic value. The textbook examples (S0 = 230, K = 210, tau = 0.5, sigma = 0.25, r = 0.04545) reproduce Tables 8.3 and 8.4 (Tables 8.2 and 8.3 of the fifth edition) to the last printed digit; Figures 8.2 and 8.3 add an assumed continuous dividend yield d = 5%. The real-data examples run from 27 August to 25 November 2026, as in Chapters 1 and 7: a put on Amazon (AMZN.US, strike 255 USD), options on the euro (EURUSD.FOREX, Monday to Friday closes, strike 1.17 USD) and options on Pfizer (PFE.US, strike 28 USD, ex-dividend 6 November 2026 with 0.43 USD). The data are the Chapter 7 snapshots (EODHD); the domestic rate is the one-year Treasury zero yield SVENY01 of the Federal Reserve and the euro rate the one-year ECB AAA spot rate, both on 27 August 2026. Volatilities are computed from the 60 daily log returns before 27 August 2026.

The hand-drawn Figures 8.1-8.4 of the fifth edition are replaced by computed figures: 8.1 now shows the Amazon put, 8.2 and 8.3 the textbook call with a dividend yield, 8.4 the trinomial scheme. Figure 8.5 and Table 8.5 are new.

## Quantlets

| Quantlet folder | Example or result |
| --- | --- |
| [SFEamerPut](SFEamerPut/) | European and American put on Amazon, critical price S** (Figure 8.1), Section 8.1 |
| [SFEexerBoundary](SFEexerBoundary/) | Exercise boundary S*(t) of an American call with dividend yield (Figure 8.2), Section 8.1 |
| [SFEamerCall](SFEamerCall/) | European and American call with and without dividend yield (Figure 8.3), Section 8.1 |
| [SFEamerEuro](SFEamerEuro/) | Call and put on the euro, bounds of Theorem 8.2, early exercise of the put on 24 September 2026, Sections 8.1 and 8.3 |
| [SFEtrinomScheme](SFEtrinomScheme/) | One step of the trinomial model (Figure 8.4), Section 8.2 |
| [SFEtriTree](SFEtriTree/) | Trinomial trees a.) and b.) for the textbook call and put (Tables 8.3, 8.4), Section 8.2 |
| [SFEamznPut](SFEamznPut/) | Amazon put along the observed path (Figure 8.5), Section 8.3 |
| [SFEamerPfizer](SFEamerPfizer/) | Pfizer options with a discrete dividend, early exercise on 5 November 2026 (Table 8.5), Section 8.3 |

## Checking answers

`reproduce.py` stops with an error if a Quantlet no longer reproduces a value quoted in the text: the textbook values of Tables 8.3 and 8.4, the equality of the n-step trinomial and 2n-step binomial prices, the equality of American and European calls without dividends (Theorem 8.1), the bounds of Theorem 8.2 for Pfizer and the euro, and the early exercise decisions of Section 8.3.
