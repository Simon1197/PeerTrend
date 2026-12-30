# PeerTrend

PeerTrend is a 2D-CNN + LSTM model that predicts next-day stock price direction (up / down) from a 40-day window of prices and technical indicators. The tickers passed in one run are trained as a group: one model, with each ticker as an input channel and one output per ticker.

Training runs in two phases:

- **Phase 1**: bulk training on the history up to 3 months before the training cutoff. The last 15% of these samples is held out for early stopping.
- **Phase 2**: walk-forward over the test window. The Phase 1 model is fine-tuned for one epoch every day on an expanding window, which starts 365 rows before the first test day and ends the day before the predicted day. It then predicts the next-day direction.

![Architecture](docs/architecture.svg)

The diagram source is [`docs/architecture.drawio`](docs/architecture.drawio) and can be edited at [app.diagrams.net](https://app.diagrams.net).

------
# Data

`data/new/stocks/<TICKER>/` holds one folder per ticker. The folder contains `stocks_ts_<TICKER>_*.csv` (daily OHLCV, adjusted close, RSI, EMA, MACD, SAR, Bollinger Bands, stochastic oscillator, next/previous-day close and trend). `data/2025/stocks/` holds the same data up to 2026 for the 2025 test window.

Tickers: ADBE, AMT, AMZN, ATVI, BIO, CVS, EBAY, GOOG, IBM, JNJ, JPM, NDAQ, NFLX, NVDA, PLD, SBUX, SCHW, VICI. The 2025 data covers only 17 of these 18 tickers: ATVI is missing because it was delisted in 2023.

------
# Usage

Dependencies for all scripts are listed in `requirements.txt` (TensorFlow 2.16 / Keras 3, tested with Python 3.11).

```
pip install -r requirements.txt
python multi_stock_d2-3-2_newtickers.py TICKER[,TICKER...] [TREND]
```

- `TICKER`: one or more tickers, comma-separated, e.g. `adbe` or `adbe,ibm,nvda` (default: `amd`)
- `TREND`: `downtrend`, `uptrend` or `2025` (default: `downtrend`)

Example:

```
python multi_stock_d2-3-2_newtickers.py adbe,ibm downtrend
```

The paper trains one model per cluster, i.e. one run for each of these groups:

| Cluster | `TICKER` argument |
|---|---|
| 1 | `adbe,ibm` |
| 2 | `pld,vici` |
| 3 | `atvi,goog,nflx,amzn,ebay,sbux,jpm,ndaq,schw,bio,jnj,cvs,nvda,amt` (without `atvi` for `2025`) |

Optional environment variables:

| Variable | Effect |
|---|---|
| `CNN2D_TUNE=1` | Tuning mode, which never touches the test window. The whole schedule moves 3 months earlier, so Phase 2 runs over the 3 months between the Phase 1 end and the training cutoff. |
| `CNN2D_OUT_DIR=path` | Writes the results to `path` instead of the default output folder. |
| `CNN2D_LSTM_ARCH=none` | Trains the model without the LSTM (see [Ablation](#ablation)). |
| `CNN2D_SAVE_VIZ=1` | Also saves the models and layer outputs needed for the [explainability](#explainability) plots. |

```
CNN2D_TUNE=1 python multi_stock_d2-3-2_newtickers.py pld,vici downtrend
```

------
# Test windows

The evaluation windows are constants at the top of `multi_stock_d2-3-2_newtickers.py` and of the baseline scripts:

| Trend | Test window | Training cutoff |
|---|---|---|
| `downtrend` | 2022-01-01 to 2022-09-20 | 2021-12-31 |
| `uptrend` | 2021-07-01 to 2021-12-30 | 2021-06-30 |
| `2025` | 2025-01-02 to 2025-12-31 | 2024-12-31 |

------
# Output

Results are written to `outputs/stock_info/2dcnn/<trend>_stackModelTrain_<ticker>.csv` (`outputs/stock_info/2dcnn_2025/` for `2025`), one row per test day:

| Column | Meaning |
|---|---|
| `predicted_CNN` | model output, probability that the next day closes higher |
| `diff_p` | predicted direction (`1` if `predicted_CNN` > 0.5) |
| `diff` | actual direction (`1` if next-day close > close) |
| `actual` | closing price on that day |
| `NextDayInfoNorm` | standardized previous-day close |

A confusion matrix per ticker is printed at the end of the run.

------
# Baselines

`baseline/` contains the 11 comparison models, evaluated on the same test windows:

| Script | Models (`--models` name) |
|---|---|
| `baseline.py` | Bi-LSTM (`bilstm`), CNN-Seq2Seq (`cnn_seq2seq`), Attention-CNN-LSTM (`attention`), Dilated CNN Seq2Seq (`dilated_cnn_seq2seq`), CNN-LSTM (`cnn_lstm`), GRU-CNN (`gru_cnn`), LSTM (`lstm`), ARIMA (`arima`), GBTs (`gbt`), Ensemble (`ensemble`, majority vote of the first six) |
| `gcn_lstm_withoutbert.py` | GCN-LSTM (`gcn`, started by `baseline.py`) |

```
python baseline/baseline.py --ticker ADBE --trend uptrend                      # all 11 models
python baseline/baseline.py --ticker ADBE --trend uptrend --models arima gbt   # a subset
bash baseline/run_all_baselines.sh                                             # all tickers, all windows
```

Predictions are written to `outputs/stock_info/baseline_nn/`, `baseline_text/` and `gcn/` (not tracked in git).

------
# Trading strategies

`evaluation/trading_strategies.py` simulates trading on the prediction files, with 10,000 per stock and no transaction costs by default:

| Strategy | Rule |
|---|---|
| Single-stock | Buy up to k shares when the prediction is up, sell up to k when it is down. Mean over k = 1, 5, 10, with and without a forced buy on the first day. |
| Swing | Same rule, but a trade is made only when the predictions of three consecutive days agree. Mean over k = 1, 5, 10. |
| Equal-weight portfolio | One account for all stocks, divided every day equally among the stocks predicted to rise. |
| Buy and hold | Every stock is bought on the first day and held to the last day. |

```
python evaluation/trading_strategies.py                              # all three windows
python evaluation/trading_strategies.py --trend 2025 --cost-bps 10   # one window, with costs
```

It reports the gain for every strategy, plus the Sharpe ratio and the maximum drawdown for the equal-weight portfolio and buy and hold. Baselines are included once `baseline/run_all_baselines.sh` has written their predictions. Swing trading and the portfolios use only the days that all included models have in common. Results are written to `outputs/trading/` (not tracked in git).

------
# Ablation

Three variants are compared on `uptrend` and `downtrend`: the proposed model, one without clustering (one model for all 18 stocks) and one without the LSTM.

```
bash ablation/run_ablation.sh            # trains the three variants
python ablation/summarize_ablation.py    # averages over the 18 stocks
```

The table contains the single-stock trading gain, macro-F1, balanced accuracy, MCC and directional accuracy. Results are written to `outputs/ablation_runs/` (not tracked in git).

------
# Explainability

`visualize_layers.py` plots what the convolutional layers and the LSTM respond to. It needs a run made with `CNN2D_SAVE_VIZ=1`, and the same tickers in the same order:

```
CNN2D_SAVE_VIZ=1 CNN2D_OUT_DIR=outputs/viz_run python multi_stock_d2-3-2_newtickers.py adbe,ibm uptrend
python visualize_layers.py outputs/viz_run adbe,ibm uptrend
```

Figures and a text summary are written to `outputs/viz_run/viz/`.

------
# Node2vec clustering

`node2vec-clustering/node2vec_clustering.py` groups the 18 tickers into clusters of similar stocks. It is a standalone script; the 2D-CNN does not read its output.

![Node2vec clustering](docs/node2vec_clustering.svg)

The diagram source is [`docs/node2vec_clustering.drawio`](docs/node2vec_clustering.drawio).

It uses its own copy of the price data, `node2vec-clustering/data/S&P500/<SECTOR>/<TICKER>/stocks_ts_<TICKER>_2021-1-4_2022-9-20.csv`, with three tickers from each of six sectors (communication services, consumer discretionary, financials, healthcare, information technology, real estate).

Steps:

1. **Price graph.** Computes the Pearson correlation of closing prices between every pair of stocks. Negative correlations are set to 0, the diagonal is removed, and edges below `tau = 0.3` are dropped.
2. **Indicator graph.** Computes a stock-by-stock correlation matrix for each of 10 indicators (RSI, 12/26-day EMA, MACD, SAR, Bollinger upper/middle/lower band, slow %K/%D) and averages them into one matrix. The same clipping is applied, with `tau = 0.1`.
3. **Node2vec embeddings.** Embeds each graph with node2vec (`walk_length=30`, `num_walks=200`, window 10). Dimensions 4, 8 and 16 are compared by the Spearman correlation between graph edge weights and embedding cosine similarity.
4. **K-means.** Concatenates the two embeddings per stock and runs K-means for K = 2 to 9. The cluster assignment for each K is printed, and the best K is chosen by silhouette score.

Run it from inside the folder, because the input paths are relative and the plots are saved to the current directory:

```
cd node2vec-clustering
python node2vec_clustering.py
```

Output (PDF; a copy is kept in `node2vec_clustering_output/`):

| File | Content |
|---|---|
| `corr_matrix_original.pdf` | closing-price correlation matrix |
| `corr_matrix_mod.pdf` | the same matrix with negative values set to 0 |
| `corr_matrix_indicators.pdf` | averaged indicator correlation matrix |
| `kmeans_elbow.pdf` | K-means inertia vs K |
| `kmeans_silhouette.pdf` | silhouette score vs K |
