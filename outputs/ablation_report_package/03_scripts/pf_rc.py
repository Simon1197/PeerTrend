"""Portfolio gains with the exact algorithm of results_check.py (buy_stock /
buy_hold_strategy copied without the prints), applied to the 2D-CNN prediction files.

results_check.py conventions:
  * prices: 'close' of the stock file, rows with start_date <= date < end_date
  * predictions merged on the same date; trade at that day's close
  * max_stocks in [1, 5, 10], force_buy in [True, False]  -> 6 runs per model
  * buy_stock loops over range(n-1) and liquidates at index n-2
"""
import sys, glob, os
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path('C:/Users/joy09/2D-CNN/2dcnn_multi_stock')
WIN = {'uptrend': ('2021-07-01', '2021-12-31'), 'downtrend': ('2022-01-03', '2022-09-20')}


def buy_stock(real_movement, signal, initial_money=10000, max_buy=10, max_sell=10, force_buy=True):
    starting_money = initial_money
    current_inventory = 0
    i = 0
    for i in range(real_movement.shape[0] - 1):
        state = signal[i]
        if force_buy and i == 0:
            state = 1
        if state == 1:
            shares = initial_money // real_movement[i]
            if shares >= 1:
                buy_units = max_buy if shares > max_buy else shares
                initial_money -= buy_units * real_movement[i]
                current_inventory += buy_units
        elif state == 0:
            if current_inventory != 0:
                sell_units = max_sell if current_inventory > max_sell else current_inventory
                current_inventory -= sell_units
                initial_money += sell_units * real_movement[i]
    if current_inventory > 0:
        initial_money += current_inventory * real_movement[i]
    return (initial_money - starting_money) / starting_money * 100


def buy_hold(real_movement, initial_money=10000):
    starting_money = initial_money
    shares = initial_money // real_movement[0]
    inv = 0
    if shares >= 1:
        initial_money -= shares * real_movement[0]
        inv = shares
    initial_money += inv * real_movement[real_movement.shape[0] - 1]
    return (initial_money - starting_money) / starting_money * 100


def price(t):
    f = max(glob.glob(str(ROOT / f'data/new/stocks/{t.upper()}/stocks_ts_{t.upper()}_*.csv')), key=os.path.getsize)
    d = pd.read_csv(f, encoding='utf-8-sig'); d['date'] = pd.to_datetime(d['date'])
    return d[['date', 'close']]


def run(pred_csv, t, trend):
    p = pd.read_csv(pred_csv); p['date'] = pd.to_datetime(p['date'])
    s, e = WIN[trend]
    px = price(t); px = px[(px.date >= s) & (px.date < e)]
    m = p.merge(px, on='date')
    close, sig = m['close'].reset_index(drop=True), m['diff_p'].astype(int).reset_index(drop=True)
    out = {'n': len(m), 'bh': buy_hold(close)}
    for fb in (True, False):
        for k in (1, 5, 10):
            out[f'{"force" if fb else "noforce"}_{k}'] = buy_stock(close, sig, max_buy=k, max_sell=k, force_buy=fb)
    g = [out[f'force_{k}'] for k in (1, 5, 10)]; h = [out[f'noforce_{k}'] for k in (1, 5, 10)]
    out.update(mean_force=np.mean(g), mean_noforce=np.mean(h), mean_all=np.mean(g + h))
    return out


if __name__ == '__main__':
    T18 = 'atvi goog nflx amzn ebay sbux adbe ibm nvda amt pld vici jnj cvs bio jpm ndaq schw'.split()
    rows = []
    for t in T18:
        for tr in ('uptrend', 'downtrend'):
            for src, pat in (('old', f'outputs/stock_info/2dcnn/{tr}_stackModelTrain_{t}.csv'),
                             ('s1', f'outputs/best_channel_time/seed1/*/predictions/{tr}_stackModelTrain_{t}.csv'),
                             ('s2', f'outputs/best_channel_time/seed2/*/predictions/{tr}_stackModelTrain_{t}.csv'),
                             ('s3', f'outputs/best_channel_time/seed3/*/predictions/{tr}_stackModelTrain_{t}.csv')):
                rows.append(dict(ticker=t.upper(), trend='up' if tr == 'uptrend' else 'dn', src=src, **run(glob.glob(str(ROOT / pat))[0], t, tr)))
    pd.DataFrame(rows).to_csv(sys.argv[1], index=False)
    print('rows', len(rows))
