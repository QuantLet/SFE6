# Chapter 19 · Neural Networks and Deep Learning

Run `python reproduce.py` from this directory to regenerate the chapter figures, the table bodies in `tables/` and the numbers used in LaTeX (`chapter_values.tex`); it takes about two minutes on a computer with 18 cores. Each Quantlet folder contains its Metainfo.txt, executable Python script, pinned requirements and generated outputs.

## Data and conventions

The Quantlets import the data and the network functions from each other, so keep the folders next to each other. `SFEnnfit` contains the data, the feedforward networks, the training (Adam, weight decay, early stopping, ensembles) and the Diebold-Mariano test; `SFEvanishing` contains the recurrent and LSTM networks.

- **`SFEnnfit/observations.csv`** (EODHD): JPY/USD from January 1996; BMW, Mercedes-Benz, Volkswagen, S&P 500 and VIX from January 2000; Bitcoin, Dash, XRP, Monero, Litecoin, Dogecoin, Nxt and Namecoin in USD with trading volume from July 2014; until November 2026 (Nxt until June 2025).
- **`SFElstmvol/observations.csv`** (Binance): daily realised variances of BTC/USDT from 5-minute returns, January 2018 to November 2026, the data of `Ch13/SFEharRV`.
- All forecasts use past data only. Networks are estimated in double precision on the CPU with one thread per process, seed 2026, so that the results are reproducible.

## Quantlets

| Quantlet folder | Example or result |
| --- | --- |
| [SFEerrorsurf](SFEerrorsurf/) | Error surface of a single neuron for the OR function with threshold and logistic activation function (Figure 19.4). |
| [SFEactivation](SFEactivation/) | Activation functions and their derivatives: logistic function, tanh, ReLU and GELU (Figure 19.7). |
| [SFEdescgrad](SFEdescgrad/) | Paths of gradient descent, stochastic gradient descent and Adam on the error surface of a neuron (Figure 19.9). |
| [SFEnnfit](SFEnnfit/) | Bias and variance of network estimates of a regression function; data and network functions of the chapter (Figure 19.10). |
| [SFEnncurse](SFEnncurse/) | Estimation error of a neural network, the local linear estimator and linear regression as a function of the dimension (Figure 19.11). |
| [SFEvanishing](SFEvanishing/) | Vanishing and exploding gradients of recurrent networks and memory of an LSTM network (Figure 19.16). |
| [SFEnnjpyusd](SFEnnjpyusd/) | Forecasts of the exchange rate JPY/USD with neural networks: levels against returns (Table 19.1, Figure 19.17). |
| [SFElstmvol](SFElstmvol/) | Forecasts of the realised variance of bitcoin with linear regressions, feedforward and LSTM networks (Table 19.2, Figure 19.18). |
| [SFEnncrypto](SFEnncrypto/) | Trading strategies with neural networks for eight cryptocurrencies, 2016-2026, and selection of the best of 80 networks (Table 19.3, Figures 19.19 and 19.20). |
| [SFEnnarch](SFEnnarch/) | Conditional volatility of BMW with neural networks and GARCH (Table 19.4, Figure 19.21). |
| [SFEnnvar](SFEnnvar/) | Value at Risk with neural networks and quantile regression: backtest for BMW and the S&P 500 (Table 19.5, Figure 19.22). |

## Checking answers

`reproduce.py` stops with an error if a Quantlet no longer reproduces the properties the text relies on.
