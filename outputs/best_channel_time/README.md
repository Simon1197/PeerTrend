# best_channel_time

目前表現最好的設定：**通道式合併、原始輸入、time 架構**，seed 1–3，兩個測試期：

- downtrend：2022-01-03 ~ 2022-09-20（180 天），訓練資料截到 2021-12-31
- uptrend：2021-07-01 ~ 2021-12-31（127 天），訓練資料截到 2021-06-30

每個子資料夾裡，檔名開頭的 `downtrend_` / `uptrend_` 表示所屬期間；`metrics/` 裡沒有前綴的檔案是 downtrend，`uptrend_` 開頭的是 uptrend。

這個資料夾是從 `outputs/stock_info/` 複製出來的整理版；原始資料夾和其他對照實驗已於 2026-10-21 移到 `../../_archive_20261021/stock_info/`。

## 設定

| 項目 | 值 |
|---|---|
| 合併方式 | `CNN2D_JOINT=1`：同組股票疊成輸入通道，一組一個模型，每檔一個輸出 |
| 架構 | `CNN2D_LSTM_ARCH=time`：Conv2D×3 → Reshape(10,1024) → LayerNorm → Dense(64) → LSTM(64) |
| Phase 1 學習率 | `CNN2D_PHASE1_LR=0.001`，Adam clipnorm=1.0 |
| 每日微調視窗 | expanding（從測試首日前 365 列起，每天加一筆） |
| 輸入特徵 | 原始 17 個（`CNN2D_FEATS` 未設定） |
| 標籤 | 隔日收盤 > 當日收盤 → 1，否則 0 |

以上都是腳本的預設值，重現時只需設定 `CNN2D_SEED`、`CNN2D_OUT_DIR`、`CNN2D_SAVE_VIZ=1`、`PYTHONUTF8=1`。

## 結構

```
best_channel_time/
├─ metrics/
│  ├─ summary_by_group.csv          各組與 18 檔合計的 3-seed 平均
│  ├─ metrics_by_group_seed.csv     各組 × 各 seed
│  ├─ metrics_per_ticker_mean.csv   各檔的 3-seed 平均
│  ├─ metrics_per_ticker_seed.csv   各檔 × 各 seed
│  └─ portfolio_rows.csv            portfolio_analysis 交易模擬的逐列結果
└─ seed{1,2,3}/
   ├─ g1_adbe_ibm/
   ├─ g2_pld_vici/
   └─ g3_14tickers/
      ├─ predictions/   downtrend_stackModelTrain_<ticker>.csv（每檔 180 天）
      ├─ viz/           conv_/lstm_<ticker>.png、drift_..._group_*.png、summary_downtrend.txt
      ├─ models/        Phase 1 模型、每 30 天的模型快照、每檔的中間層紀錄 .npz
      └─ logs/          訓練 log 與畫圖 log
```

## 圖片說明

- `conv_downtrend_<ticker>.png`：該檔的輸入視窗、三層卷積的平均輸出、輸入重要性（saliency）；最右上是「這檔的預測受組內哪幾檔輸入影響」。
- `lstm_downtrend_<ticker>.png`：單日預測內 LSTM 的狀態與閘門、該檔每日預測機率、整個測試期的 LSTM 輸出。
- `drift_downtrend_group_<first>-<last>.png`：每日微調讓各層權重離 Phase 1 多遠。模型是整組共用的，所以一組一張。

卷積層和 LSTM 是整組共用的；同組各檔的圖只有輸入、預測機率、saliency 不同。

## 來源

| 組別 | 來源資料夾 |
|---|---|
| g1 | `stock_info/2dcnn_run_20261013_joint_time_s{1,2,3}` |
| g2 | `stock_info/2dcnn_run_20261014_joint_time_g2_s{1,2,3}` |
| g3 | `stock_info/2dcnn_run_20261013_joint_g3_time_s{1,2,3}` |
| uptrend（三組） | `stock_info/2dcnn_run_20261014_up_joint_time_{g1,g2,g3}_s{1,2,3}` |

g2 是重跑的：原本 g1 和 g2 寫進同一個資料夾，g2 的模型檔被 g1 蓋掉。重跑後的預測 CSV 和原本的逐位元組相同。

## 指標欄位

DA = 方向準確率，BA = 平衡準確率，MCC，ROC_AUC，Brier（越低越好），pred_up = 預測上漲的比例。
交易欄位用 `portfolio_analysis.py` 的信心門檻策略（0.45 / 0.55，每次最多 10 股，隔日開盤價成交，起始資金 10,000）。
