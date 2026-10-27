# ablation

兩個消融實驗，和 `../best_channel_time`（完整模型：Node2Vec 分群、通道式合併、CNN + LSTM）比較。
三個設定都是 seed 1–3，兩個測試期（downtrend 2022-01-03 ~ 2022-09-20、uptrend 2021-07-01 ~ 2021-12-31），其他設定都相同。

| 資料夾 | 改了什麼 | 環境變數 |
|---|---|---|
| `all18_joint/seed{1,2,3}/all18/` | 不分群：18 檔全部疊成通道，一個模型一起訓練 | `CNN2D_JOINT=1`，tickers 給全部 18 檔 |
| `no_lstm/seed{1,2,3}/{g1_adbe_ibm,g2_pld_vici,g3_14tickers}/` | 拿掉 LSTM：Conv2D×3 → Flatten → Dense(256) → 輸出 | `CNN2D_LSTM_ARCH=none`，分群同完整模型 |

每個 run 資料夾：`{trend}_stackModelTrain_<ticker>.csv`（預測）、`viz_artifacts/`（模型快照、中間層紀錄；no_lstm 的 `lstm_h` 存的是 Dense(256) 的輸出）、`logs/`。

## 結果檔
- `ablation_per_ticker_seed.csv`：每個設定 × seed × 期間 × 股票的指標。
- `ablation_summary.csv`：先對 18 檔平均、再對 3 個 seed 平均；`*_seed_sd` 是 seed 間標準差；`both` = 兩期平均。

指標：DA、macro F1、BA、MCC、AUC（用機率）、pred_up（預測上漲比例）、gain（論文的交易模擬，即 `results_check.py`：當日收盤價成交，Max Shares 1/5/10 × 首日強制買入與否，6 種設定平均，%）。
