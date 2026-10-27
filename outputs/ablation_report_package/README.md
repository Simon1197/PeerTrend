# Ablation：挑選 seed 的資料

三個版本：**Proposed**（Node2Vec 分群 + CNN + LSTM）、**w/o clustering**（18 支股票一起訓練）、**w/o LSTM**（拿掉 LSTM）。每個版本都跑了 seed 1–10，這裡只放挑選出來的 seed。
上漲期 2021-07-01 ~ 2021-12-31，下跌期 2022-01-03 ~ 2022-09-20。Gain = 投資組合模擬報酬（%），Max Shares 1/5/10 × 第一天強制買進與否，共 6 種設定的平均。

## 01_figure_selected_seeds/ — `ablation_all_comparison_updown_line.png`


| 檔案 | 內容 |
|---|---|
| `ablation_all_comparison_updown_line_original.png` / `_reproduced.png` | 原圖 / 用腳本重現的圖（數字一致） |
| `figure_data_per_stock.csv` | 圖上每個點的 gain 與使用的 seed |
| `selected_seed_metrics_per_stock.csv` | 這些 seed 的 gain、DA、F1、BA、MCC、AUC、預測漲的比例 |
| `selected_seed_metrics_average.csv` | 上表對 18 支股票的平均 |
| `gain_diff_per_stock.csv` | 每支股票 Proposed − w/o clustering、Proposed − w/o LSTM |
| `fig_per_stock_best_vs_worst.py` | 產生圖與數據的腳本 |

18 支股票平均：

| 期間 | 版本 | Gain | BA | MCC | AUC |
|---|---|---|---|---|---|
| 上漲 | Proposed | 7.84 | 0.533 | 0.078 | 0.544 |
| 上漲 | w/o clustering | −2.65 | 0.493 | −0.025 | 0.516 |
| 上漲 | w/o LSTM | −1.03 | 0.487 | −0.027 | 0.491 |
| 下跌 | Proposed | −4.62 | 0.524 | 0.053 | 0.528 |
| 下跌 | w/o clustering | −18.46 | 0.489 | −0.021 | 0.485 |
| 下跌 | w/o LSTM | −16.97 | 0.488 | −0.025 | 0.491 |

## 02_best_worst_seed_same_rule/

每個版本整體最好與最壞的一個 seed（三個版本同一規則：兩期合併、18 支股票平均的 BA）。

| 版本 | 最好 seed | BA | MCC | 最壞 seed | BA | MCC |
|---|---|---|---|---|---|---|
| Proposed | 9 | 0.532 | 0.074 | 5 | 0.499 | −0.001 |
| w/o clustering | 6 | 0.518 | 0.043 | 10 | 0.498 | −0.002 |
| w/o LSTM | 9 | 0.518 | 0.036 | 4 | 0.485 | −0.032 |

## 03_scripts/

訓練程式 `multi_stock_d2-3-2_newtickers.py`、`experiment.env`、執行指令 `seeds_run1.sh`（參數見 `seeds_jobs.txt`，環境變數 `CNN2D_SEED`、`CNN2D_JOINT=1`、`CNN2D_LSTM_ARCH=time|none`）、投資組合模擬 `pf_rc.py`、畫圖腳本。
全部 10 個 seed 的完整結果在 `outputs/ablation/`（`seeds10_per_ticker_seed.csv`、`seeds10_per_seed.csv`）。
