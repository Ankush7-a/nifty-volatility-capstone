# Forecasting Nifty 50 volatility with machine learning

**Ankush Shah** · AI for Finance, MiF AG-1, IE Business School · Capstone project, Type A (free application)

Does an LSTM network forecast tomorrow's volatility of the Nifty 50 better than the bank-standard EWMA (RiskMetrics), the HAR model and India VIX, and is the better forecast worth money to an investor?

## Run it

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ankush7-a/nifty-volatility-capstone/blob/main/nifty_volatility_capstone.ipynb)

Click the button above to open `nifty_volatility_capstone.ipynb` in Google Colab, then choose *Runtime → Run all*. No account, key or upload is needed: the data are in `data/`. The full run takes about 45–55 minutes on the free Colab CPU, almost all of it the yearly training of the networks (Steps 5 and 8). The notebook is saved with its outputs, so every result in the manuscript can be read without re-running it.

## Contents

| File | What it is |
|---|---|
| `nifty_volatility_capstone.ipynb` | The full analysis, with outputs |
| `data/nifty50_daily.csv` | Nifty 50 daily prices, 17 Sep 2007 – 4 Dec 2026 (Yahoo Finance, `^NSEI`) |
| `data/indiavix_daily.csv` | India VIX daily, 3 Mar 2008 – 4 Dec 2026 (Yahoo Finance, `^INDIAVIX`) |
| `data/nifty50_nse_2002_2009.csv` | Nifty 50 daily prices, 1 Jan 2002 – 31 Dec 2009, from the official NSE index files (used in the Step 8 robustness check) |
| `requirements.txt` | Python packages (all preinstalled on Colab) |

## Method in one paragraph

Daily volatility is measured from the high and low of each day (Parkinson, 1980). Each model forecasts tomorrow's log volatility from information available at today's close. Models are refitted every year on all earlier data and tested on the following year (walk-forward, 2014–2026, 3,175 out-of-sample days). Benchmarks: tomorrow = today, 30-day average, EWMA 0.94, India VIX, HAR (Corsi, 2009). Machine learning: a linear model on 30 days and an LSTM (16 units, three seeds averaged), each also with India VIX added. Evaluation: R², MAE, QLIKE and Diebold–Mariano tests; results by year and regime; risk buckets; and a volatility-targeting strategy with a 20% no-trade band and 5 bp costs. A robustness check retrains the price-only models with history from 2002.

## Reproducibility

Seeds are fixed. Linear models reproduce exactly. LSTM results can differ in the third decimal across TensorFlow versions and processors; the saved outputs were produced with TensorFlow 2.22 on CPU.

*Developed with the assistance of Claude (Anthropic); see the manuscript's AI disclosure.*
