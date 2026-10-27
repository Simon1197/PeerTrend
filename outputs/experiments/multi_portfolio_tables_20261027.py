"""Per-stock and portfolio results of the equal-weight long strategy, for the LaTeX tables
in outputs/multi_portfolio_results.tex.

Per stock: the single-stock version of the strategy (10,000 in the stock when it is
predicted up, in cash otherwise, whole shares, trade at the close). Portfolio: one
180,000 account, equal weights over the stocks predicted up each day (ew_long of
multi_stock_portfolio_20261027.py). Same common decision days as that script."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import multi_stock_portfolio_20261027 as M  # noqa: E402

OUT = M.ROOT / 'outputs' / 'multi_stock_portfolio_20261027' / 'ew_long_per_stock.csv'
MODELS = ['2D-CNN (best-of)', '2D-CNN (all new)', 'LSTM', 'Bi-LSTM', 'CNN-LSTM', 'GRU-CNN', 'CNN-Seq2Seq',
          'Dilated CNN Seq2Seq', 'Attention-CNN-LSTM', 'Ensemble', 'Multimodal', 'ARIMA', 'Polarity',
          'GBTs (leak-free)']


def common_days(per, px):
    common = None
    for sig, _ in per.values():
        ok = sig.dropna().index
        common = ok if common is None else common.intersection(ok)
    return common.intersection(px.dropna().index).sort_values()


def main():
    px_all = M.prices()
    signals = M.load_signals(px_all)
    rows = []
    for trend, per in signals.items():
        days = common_days(per, px_all)
        px = px_all.loc[days, M.TICKERS]
        for cost_bps in M.COSTS_BPS:
            cost = cost_bps / 1e4
            for t in M.TICKERS:
                shares = np.floor(M.CAPITAL_PER_STOCK / (px[t].iloc[0] * (1 + cost)))
                end = M.CAPITAL_PER_STOCK - shares * px[t].iloc[0] * (1 + cost) + shares * px[t].iloc[-1] * (1 - cost)
                rows.append(dict(trend=trend, cost_bps=cost_bps, model='Buy and hold', unit=t,
                                 gain=(end / M.CAPITAL_PER_STOCK - 1) * 100))
                for model in MODELS:
                    sig = per[model][0].loc[days, [t]].astype(float)
                    eq, _ = M.weights_engine(px[[t]], sig, cost, M.CAPITAL_PER_STOCK)
                    rows.append(dict(trend=trend, cost_bps=cost_bps, model=model, unit=t,
                                     **M.stats(eq, M.CAPITAL_PER_STOCK)))
            capital = M.CAPITAL_PER_STOCK * len(M.TICKERS)
            shares = np.floor(M.CAPITAL_PER_STOCK / (px.values[0] * (1 + cost)))
            cash = capital - shares @ px.values[0] * (1 + cost)
            eq = cash + px.values @ shares
            eq[-1] = cash + shares @ px.values[-1] * (1 - cost)
            rows.append(dict(trend=trend, cost_bps=cost_bps, model='Buy and hold', unit='Portfolio',
                             **M.stats(eq, capital)))
            for model in MODELS:
                sig = per[model][0].loc[days, M.TICKERS].astype(int)
                w = sig.div(sig.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
                eq, info = M.weights_engine(px, w, cost, capital)
                rows.append(dict(trend=trend, cost_bps=cost_bps, model=model, unit='Portfolio',
                                 **M.stats(eq, capital), turnover=info['turnover']))
        print(trend, len(days), days[0].date(), days[-1].date())
    res = pd.DataFrame(rows)
    res.to_csv(OUT, index=False, float_format='%.4f')
    print(OUT)


if __name__ == '__main__':
    main()
