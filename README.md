# 2D-CNN

A 2D-CNN + LSTM model that predicts next-day stock price direction (up / down) from a 40-day window of prices and technical indicators. One model is trained per ticker.

![Architecture](docs/architecture.svg)

The diagram source is [`docs/architecture.drawio`](docs/architecture.drawio) and can be edited at [app.diagrams.net](https://app.diagrams.net).

------
# Data

`data/new/stocks/<TICKER>/` holds one folder per ticker. The model only reads `stocks_ts_<TICKER>_*.csv` (daily OHLCV, adjusted close, RSI, EMA, MACD, SAR, Bollinger Bands, stochastic oscillator, next/previous-day close and trend). The news headline files in the same folders are not used by this script.

Tickers: ADBE, AMT, AMZN, ATVI, BIO, CVS, EBAY, GOOG, IBM, JNJ, JPM, NDAQ, NFLX, NVDA, PLD, SBUX, SCHW, VICI.

------
# Usage

Dependencies are listed in `requirements.txt` (TensorFlow 2.16 / Keras 3). The script also needs `psutil`.

```
pip install -r requirements.txt psutil
python multi_stock_d2-3-2_newtickers.py TICKER[,TICKER...] [TREND]
```

- `TICKER`: one or more tickers, comma-separated, e.g. `adbe` or `adbe,ibm,nvda` (default: `amd`)
- `TREND`: `downtrend` or `uptrend` (default: `downtrend`)

Example:

```
python multi_stock_d2-3-2_newtickers.py adbe,ibm downtrend
```

------
# Test windows

The evaluation windows are read from `experiment.env`:

| Trend | Test window | Training cutoff |
|---|---|---|
| `downtrend` | 2022-01-01 to 2022-09-20 | 2021-12-31 |
| `uptrend` | 2021-07-01 to 2021-12-30 | 2021-06-30 |

------
# Output

Results are written to `outputs/stock_info/2dcnn/<trend>_stackModelTrain_<ticker>.csv`, one row per test day:

| Column | Meaning |
|---|---|
| `predicted_CNN` | model output, probability that the next day closes higher |
| `diff_p` | predicted direction (`1` if `predicted_CNN` > 0.5) |
| `diff` | actual direction (`1` if next-day close > close) |
| `actual` | closing price on that day |

A confusion matrix per ticker is printed at the end of the run.
