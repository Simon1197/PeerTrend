# multi_stock_portfolio_20261027

18 檔股票共用一個帳戶的 portfolio 模擬。程式：`outputs/experiments/multi_stock_portfolio_20261027.py`。

## 設定（與單股模擬 `pf_rc.py` / `results_check.py` 相同的部分）

- 決策日 d 的訊號 = 對 d→d+1 漲跌的預測，於 d 收盤價成交。
- 2D-CNN 檔案的日期就是決策日；zip 裡 baseline 檔案的日期是目標日，所以往前移一個交易日（單股表格的 `aligned`）。
- 起始資金 18 × 10,000 = 180,000，等於把 18 個單股帳戶合併。
- 所有部位都是整數股，每天檢查現金不可為負（程式內有 assert）。
- 兩期都只用所有模型、所有股票都有訊號的共同決策日：uptrend 118 天（2021-07-01 至 2021-12-29），downtrend 172 天（2022-01-03 至 2022-09-19）。
- 交易成本 0 與 10 bps（每邊）。

## 策略

| strategy | 說明 |
|---|---|
| `share_rule (mean of 6)` | 單股的 `buy_stock` 規則用在共用現金：預測漲買最多 k 股、預測跌賣最多 k 股，k = 1/5/10 × 首日強制買入與否，6 組取平均。先賣後買；現金不夠時只買得起的整數股（有機率的模型依機率高低排序下單）。和單股一樣最後一天不交易，於倒數第二天收盤清倉。 |
| `share_rule separate accounts (mean of 6)` | 對照組：18 個獨立的 10,000 帳戶、同樣的天數，等於單股結果的平均。 |
| `ew_long` | 每天平均分配資金給預測會漲的股票，其餘持現金。 |
| `topk_3` / `topk_5` | 每天買預測機率最高的 3 / 5 檔（只限有連續輸出的模型：2D-CNN、LSTM、GBTs、Polarity 分數）。 |
| `buy_hold` | 第一天每檔投入 10,000，持有到最後一天。 |

## 驗證

- 一檔股票、10,000 資金時，`share_rule` 和 `pf_rc.run` 的 36 × 6 個結果完全相同（差 0）。
- 留一檔出去（leave-one-out）重算 `ew_long`，2D-CNN uptrend 仍在 +29%～+46%（all new）/ +23%～+28%（best-of）。

## 檔案

- `portfolio_results.csv`：所有模型 × 期間 × 成本 × 策略（含 share_rule 的 6 個子設定），欄位 gain(%)、sharpe（年化）、mdd(%)、turnover（交易金額 / 平均淨值）、cash_bound_orders（因現金不足沒買滿的次數）、min_cash 等。
- `portfolio_summary.csv`：只留主要策略。
- `equity_curves.csv`：每日淨值。
- `run_log.txt`：執行紀錄。

## 注意

- `2D-CNN (best-of)` 的來源是用測試期報酬挑的，結果偏樂觀；`2D-CNN (all new)`（`outputs/archive/stock_info_2dcnn_pre_best_of_old_new_20261022/`）沒有這個問題。
- best-of 在 uptrend 有 7 檔機率幾乎是常數（std < 0.02），top-k 對它們的排序沒有意義。
- GCN-LSTM 沒有逐日預測檔，未包含。
