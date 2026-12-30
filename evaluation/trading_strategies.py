"""Simulated trading on the prediction files: the three strategies of the paper.

  single   Single-stock trading. 10,000 per stock; predicted up -> buy up to k shares,
           predicted down -> sell up to k shares. Mean over k = 1, 5, 10 and over two
           variants of the first day (follow the prediction / buy in any case).
  swing    Swing trading. Same rule and budget, but a trade is made only when the
           predictions of three consecutive days agree; no forced buy.
           Mean over k = 1, 5, 10.
  equal    Equal-weight portfolio. One pooled account (10,000 x number of stocks),
           divided every day equally among the stocks predicted to rise; cash if none.
  Buy and hold: 10,000 in every stock on the first day, held to the last day.

Conventions: the signal of day d is the prediction for the move d -> d+1 and is executed
at the close of day d; whole shares only; cash never becomes negative. single and swing
do not trade on the last day and close their positions at the close of the day before.
No transaction costs unless --cost-bps is given.

Days: single uses every day a model has a prediction for; swing and equal use the days
on which every loaded model has a prediction for every stock, so their results depend
on which models are present.

Usage (from the repo root):
  python evaluation/trading_strategies.py                 # all three periods
  python evaluation/trading_strategies.py --trend 2025 --cost-bps 10
  python evaluation/trading_strategies.py --pred-dir RUN_DIR --trend uptrend

The proposed model is read from outputs/stock_info/2dcnn (2dcnn_2025 for 2025) or from
--pred-dir. Baselines are added when baseline/run_all_baselines.sh has written their
files for every stock (--baseline-root, default outputs/stock_info).
Writes <out>/trading_<trend>_summary.csv and _per_stock.csv (default outputs/trading).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TICKERS = 'ATVI GOOG NFLX AMZN EBAY SBUX ADBE IBM NVDA AMT PLD VICI JPM NDAQ SCHW JNJ CVS BIO'.split()
# first day, last day (exclusive)
WINDOWS = {'uptrend': ('2021-07-01', '2021-12-31'),
           'downtrend': ('2022-01-01', '2022-09-20'),
           '2025': ('2025-01-01', '2025-12-31')}
CAPITAL = 10000.0          # per stock
MAX_SHARES = (1, 5, 10)
CONFIRM = 3                # swing: consecutive days that have to agree
PROPOSED = 'Proposed'
BASELINES = {  # label: (folder, tag in the file name)
    'ARIMA': ('baseline_text', 'baseline_text_arima'),
    'GBTs': ('baseline_text', 'baseline_text_gbt'),
    'LSTM': ('baseline_text', 'baseline_text_lstm'),
    'Bi-LSTM': ('baseline_nn', 'baseline_new_bilstm'),
    'CNN-LSTM': ('baseline_nn', 'baseline_new_cnn_lstm'),
    'GRU-CNN': ('baseline_nn', 'baseline_new_gru_cnn'),
    'CNN-S2S': ('baseline_nn', 'baseline_new_cnn_seq2seq'),
    'Dil-CNN-S2S': ('baseline_nn', 'baseline_new_dilated_cnn_seq2seq'),
    'Att-CNN-LSTM': ('baseline_nn', 'baseline_new_attention'),
    'Ensemble': ('baseline_nn', 'baseline_new_ensemble'),
}


# ---------------------------------------------------------------- data

def tickers_of(trend):
    return [t for t in TICKERS if not (trend == '2025' and t == 'ATVI')]  # delisted in 2023


def load_prices(trend):
    """Closing prices, one column per stock."""
    root = ROOT / 'data' / ('2025' if trend == '2025' else 'new') / 'stocks'
    out = {}
    for t in tickers_of(trend):
        files = sorted((root / t).glob(f'stocks_ts_{t}_*.csv'), key=lambda p: p.stat().st_size)
        if not files:
            raise FileNotFoundError(f'no price file for {t} in {root / t}')
        d = pd.read_csv(files[-1], encoding='utf-8-sig', parse_dates=['date'])
        out[t] = d.drop_duplicates('date').set_index('date')['close']
    return pd.DataFrame(out).sort_index()


def proposed_file(folder, trend, ticker):
    """Prediction file of a stock in folder or in one of its subfolders (one per cluster)."""
    files = sorted(Path(folder).rglob(f'{trend}_stackModelTrain_{ticker.lower()}.csv'))
    if len(files) != 1:
        raise FileNotFoundError(f'expected one {trend} file for {ticker} in {folder}, found {len(files)}')
    return files[0]


def load_proposed(folder, trend):
    """Signals (1 = predicted rise) indexed by decision day."""
    out = {}
    for t in tickers_of(trend):
        d = pd.read_csv(proposed_file(folder, trend, t), parse_dates=['date'])
        out[t] = pd.Series(d['diff_p'].astype(int).values, d['date'])
    return pd.DataFrame(out)


def load_baselines(root, trend, prices):
    """Signals of every baseline that has a file for all stocks."""
    out, days = {}, prices.index
    for name, (folder, tag) in BASELINES.items():
        sig = {}
        for t in tickers_of(trend):
            files = sorted((Path(root) / folder).glob(f'new_prediction_{t.lower()}_{trend}_{tag}_*.csv'),
                           key=lambda p: p.stat().st_mtime)
            if files:
                d = pd.read_csv(files[-1], parse_dates=['signal_date'])
                sig[t] = pd.Series(d['y_PRED'].astype(int).values, d['signal_date'])
        out[name] = sig
    sig = {}
    for t in tickers_of(trend):
        f = Path(root) / 'gcn' / 'GCN_LSTMulti' / f'{t.lower()}_{trend}_GCN_LSTMulti.csv'
        if f.exists():
            d = pd.read_csv(f, parse_dates=['dates'])
            # these files are indexed by the predicted day: move back to the decision day
            pos = days.get_indexer(d['dates'])
            assert (pos > 0).all(), f'{f}: dates without a price'
            sig[t] = pd.Series(d['y_PRED'].astype(int).values, days[pos - 1])
    out['GCN-LSTM'] = sig
    complete = {}
    for name, sig in out.items():
        if len(sig) == len(tickers_of(trend)):
            complete[name] = pd.DataFrame(sig)
        else:
            print(f'[{trend}] {name}: files for {len(sig)}/{len(tickers_of(trend))} stocks, skipped')
    return complete


# ---------------------------------------------------------------- strategies

def confirmed(signal):
    """1 / 0 when the last CONFIRM predictions agree, -1 (no trade) otherwise."""
    s = pd.Series(np.asarray(signal))
    up, down = s.rolling(CONFIRM).min() == 1, s.rolling(CONFIRM).max() == 0
    return np.where(up, 1, np.where(down, 0, -1))


def share_rule(close, signal, k, force_buy=False, cost=0.0):
    """Buy / sell up to k shares a day on one stock; returns the gain in %."""
    cash, held = CAPITAL, 0
    last = len(close) - 2
    for i in range(last + 1):
        state = 1 if force_buy and i == 0 else signal[i]
        if state == 1:
            n = min(k, int(cash // (close[i] * (1 + cost))))
            cash -= n * close[i] * (1 + cost)
            held += n
        elif state == 0:
            n = min(k, held)
            cash += n * close[i] * (1 - cost)
            held -= n
    cash += held * close[last] * (1 - cost)
    return (cash / CAPITAL - 1) * 100


def single_stock(close, signal, cost=0.0):
    return float(np.mean([share_rule(close, signal, k, fb, cost) for fb in (True, False) for k in MAX_SHARES]))


def swing(close, signal, cost=0.0):
    """Gain for each Max Shares value."""
    s = confirmed(signal)
    return {k: share_rule(close, s, k, False, cost) for k in MAX_SHARES}


def equal_weight(close, signal, cost=0.0):
    """Daily equal weights over the stocks predicted up. close, signal: (days, stocks)."""
    P, S = np.asarray(close, float), np.asarray(signal, float)
    n, m = P.shape
    up = S.sum(axis=1, keepdims=True)
    W = np.divide(S, up, out=np.zeros_like(S), where=up > 0)
    cash, held, equity = CAPITAL * m, np.zeros(m, dtype=int), []
    for i in range(n):
        value = cash + held @ P[i]
        equity.append(value)
        target = np.floor(W[i] * value / (P[i] * (1 + cost))).astype(int) if i < n - 1 else np.zeros(m, dtype=int)
        sells, buys = np.clip(held - target, 0, None), np.clip(target - held, 0, None)
        cash += sells @ P[i] * (1 - cost)
        need = buys @ P[i] * (1 + cost)
        if need > cash:  # selling costs can leave slightly less cash than the targets assume
            buys = np.floor(buys * cash / need).astype(int)
        cash -= buys @ P[i] * (1 + cost)
        held = held + buys - sells
        assert cash >= -1e-6, (i, cash)
    equity[-1] = cash
    return np.array(equity)


def buy_and_hold(close, cost=0.0):
    """Equity curve of 10,000 per stock invested on the first day. close: (days, stocks)."""
    P = np.asarray(close, float)
    shares = np.floor(CAPITAL / (P[0] * (1 + cost)))
    cash = CAPITAL * P.shape[1] - shares @ P[0] * (1 + cost)
    equity = cash + P @ shares
    equity[-1] = cash + shares @ P[-1] * (1 - cost)
    return equity


def stats(equity, capital):
    """Return (%), annualized Sharpe ratio (risk-free rate 0), maximum drawdown (%)."""
    r = np.diff(equity) / equity[:-1]
    peak = np.maximum.accumulate(equity)
    return {'return': (equity[-1] / capital - 1) * 100,
            'sharpe': r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan,
            'mdd': (equity / peak - 1).min() * 100}


# ---------------------------------------------------------------- evaluation

def in_window(signals, trend):
    start, end = WINDOWS[trend]
    return signals[(signals.index >= start) & (signals.index < end)].sort_index()


def evaluate(models, prices, trend, cost=0.0):
    """models: {name: signals}. Returns (summary, per_stock) DataFrames."""
    ts = tickers_of(trend)
    models = {m: in_window(s[ts], trend) for m, s in models.items()}
    common = prices.dropna().index
    for s in models.values():
        common = common.intersection(s.dropna().index)
    common = common.sort_values()
    if len(common) <= CONFIRM:
        raise SystemExit(f'[{trend}] the models have only {len(common)} days in common')
    P = prices.loc[common, ts]
    print(f'[{trend}] swing / equal: {len(common)} common days, {common[0].date()} to {common[-1].date()}')
    summary, rows = [], []
    for name, s in models.items():
        per = []
        for t in ts:
            own = s[t].dropna().astype(int)
            own = own[own.index.isin(prices[t].dropna().index)]
            c = s.loc[common, [t]].astype(int)
            sw = swing(P[t].values, c[t].values, cost)
            per.append({'model': name, 'ticker': t,
                        'single': single_stock(prices[t].loc[own.index].values, own.values, cost),
                        **{f'swing_{k}': g for k, g in sw.items()}, 'swing': np.mean(list(sw.values())),
                        'equal': stats(equal_weight(P[[t]].values, c.values, cost), CAPITAL)['return']})
        rows += per
        means = pd.DataFrame(per).drop(columns=['model', 'ticker', 'equal']).mean()
        e = stats(equal_weight(P.values, s.loc[common, ts].values, cost), CAPITAL * len(ts))
        summary.append({'model': name, **means, **{f'equal_{k}': v for k, v in e.items()}})
    b = stats(buy_and_hold(P.values, cost), CAPITAL * len(ts))
    summary.append({'model': 'Buy and hold', **{f'equal_{k}': v for k, v in b.items()}})
    rows += [{'model': 'Buy and hold', 'ticker': t,
              'equal': stats(buy_and_hold(P[[t]].values, cost), CAPITAL)['return']} for t in ts]
    return pd.DataFrame(summary), pd.DataFrame(rows)


def main():
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument('--trend', nargs='+', choices=list(WINDOWS), default=list(WINDOWS))
    pa.add_argument('--pred-dir', help='folder with the prediction files of the proposed model')
    pa.add_argument('--baseline-root', default=ROOT / 'outputs' / 'stock_info')
    pa.add_argument('--cost-bps', type=float, default=0.0, help='cost per trade in basis points (default 0)')
    pa.add_argument('--out', type=Path, default=ROOT / 'outputs' / 'trading')
    args = pa.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for trend in args.trend:
        prices = load_prices(trend)
        folder = args.pred_dir or ROOT / 'outputs' / 'stock_info' / ('2dcnn_2025' if trend == '2025' else '2dcnn')
        models = {**load_baselines(args.baseline_root, trend, prices), PROPOSED: load_proposed(folder, trend)}
        summary, per_stock = evaluate(models, prices, trend, args.cost_bps / 1e4)
        summary.to_csv(args.out / f'trading_{trend}_summary.csv', index=False, float_format='%.4f')
        per_stock.to_csv(args.out / f'trading_{trend}_per_stock.csv', index=False, float_format='%.4f')
        print(summary.round(2).to_string(index=False), '\n')


if __name__ == '__main__':
    main()
