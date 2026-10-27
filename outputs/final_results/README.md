# final_results

論文最終表格（`../*_final.tex`）用到的逐列數字。

| 檔案 | 內容 |
|---|---|
| `2dcnn_source_per_stock_period.csv` | 每檔 × 期間（dn = downtrend，up = uptrend）的 2D-CNN 結果取自哪裡：`new` = `best_channel_time/seed1`，`old` = `../2d-CNN_output-20261014T023638Z-1-001.zip` 的舊 2D-CNN；規則是取 portfolio 平均報酬較高者（new 13 個、old 23 個） |
| `classification_all_models.csv` | 所有模型 × 股票 × 期間的分類指標（P、R、F1、BA、MCC、AUC、Brier、DA、pred_up） |
| `portfolio_all_models.csv` | 所有模型 × 股票 × 期間 × Max Shares（1/5/10）× 首日強制買入（True/False）的報酬、Sharpe、MDD；baseline 已對齊一天（`aligned`） |

交易模擬與 `results_check.py` 相同：當日收盤價成交、起始資金 10,000、表中報酬為 6 種設定的平均。
