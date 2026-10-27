"""Multi-stock swing trading (the conservative strategy of the earlier version of the paper).

  * total budget 180,000 divided evenly among the 18 stocks (10,000 each);
  * every day, for each stock, the buy_stock rule of the single-stock simulation
    (buy up to k shares / sell up to k shares, k = Max Shares in {1, 5, 10}), but a
    signal is only acted on after three days of trend confirmation, i.e. when the
    predictions of the current and the two previous days agree; otherwise no trade;
  * no forced buy on the first day; trades at the close; as in buy_stock, the last
    day is not traded and the inventory is liquidated at the close of the
    second-to-last day;
  * same common decision days and signal alignment as multi_stock_portfolio_20261027.py.
Output: outputs/multi_stock_portfolio_20261027/swing_per_stock.csv"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import multi_stock_portfolio_20261027 as M  # noqa: E402
from multi_portfolio_tables_20261027 import MODELS, common_days  # noqa: E402

OUT = M.ROOT / 'outputs' / 'multi_stock_portfolio_20261027' / 'swing_per_stock.csv'
CONFIRM = 3


def confirmed(sig):
    """1 / 0 when the last CONFIRM predictions agree, -1 (no trade) otherwise."""
    up = sig.rolling(CONFIRM).min() == 1
    down = sig.rolling(CONFIRM).max() == 0
    return pd.DataFrame(np.where(up, 1, np.where(down, 0, -1)), index=sig.index, columns=sig.columns)


def main():
    px_all = M.prices()
    signals = M.load_signals(px_all)
    rows = []
    for trend, per in signals.items():
        days = common_days(per, px_all)
        px = px_all.loc[days, M.TICKERS]
        for t in M.TICKERS:
            shares = np.floor(M.CAPITAL_PER_STOCK / px[t].iloc[0])
            gain = shares * (px[t].iloc[-1] - px[t].iloc[0]) / M.CAPITAL_PER_STOCK * 100
            rows.append(dict(trend=trend, model='Buy and hold', ticker=t, k=0, gain=gain))
        for model in MODELS:
            sig = confirmed(per[model][0].loc[days, M.TICKERS].astype(int))
            for k in (1, 5, 10):
                for t in M.TICKERS:
                    eq, info = M.share_rule(px[[t]], sig[[t]], None, k, False, 0.0, M.CAPITAL_PER_STOCK)
                    rows.append(dict(trend=trend, model=model, ticker=t, k=k,
                                     gain=(eq[-1] / M.CAPITAL_PER_STOCK - 1) * 100,
                                     trades_skipped_no_cash=info['cash_bound_orders'],
                                     min_cash=info['min_cash']))
        print(trend, len(days))
    res = pd.DataFrame(rows)
    assert (res.min_cash.dropna() >= 0).all()
    res.to_csv(OUT, index=False, float_format='%.4f')
    # the portfolio is the sum of the 18 sub-accounts, so its % gain is the mean over stocks
    port = res.groupby(['trend', 'model', 'k']).gain.mean().unstack(['trend', 'k'])
    print(port.round(2).to_string())


if __name__ == '__main__':
    main()
