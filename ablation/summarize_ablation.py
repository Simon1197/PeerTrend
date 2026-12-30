"""Ablation table: averages over the 18 stocks for each variant and period.

Reads one prediction file per stock and period from each variant's folder:
  RUNS_DIR/no_clustering, RUNS_DIR/no_lstm, RUNS_DIR/proposed   (subfolders are searched)

Usage: python ablation/summarize_ablation.py [RUNS_DIR]   (default outputs/ablation_runs)
Writes RUNS_DIR/per_stock.csv and RUNS_DIR/summary.csv.
gain: single-stock trading of evaluation/trading_strategies.py (%).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'evaluation'))
import trading_strategies as ts  # noqa: E402

VARIANTS = ['no_clustering', 'no_lstm', 'proposed']
METRICS = ['gain', 'F1', 'BA', 'MCC', 'DA']


def classification(y, p):
    tp, tn = int(((y == 1) & (p == 1)).sum()), int(((y == 0) & (p == 0)).sum())
    fp, fn = int(((y == 0) & (p == 1)).sum()), int(((y == 1) & (p == 0)).sum())
    f1 = [2 * a / (2 * a + fp + fn) if 2 * a + fp + fn else 0.0 for a in (tp, tn)]
    den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return {'F1': np.mean(f1), 'BA': (tp / max(tp + fn, 1) + tn / max(tn + fp, 1)) / 2,
            'MCC': (tp * tn - fp * fn) / den if den else 0.0, 'DA': (tp + tn) / len(y)}


def main():
    runs = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'outputs' / 'ablation_runs'
    rows = []
    for trend in ('uptrend', 'downtrend'):
        prices, tickers = ts.load_prices(trend), ts.tickers_of(trend)
        for v in VARIANTS:
            try:
                files = {t: ts.proposed_file(runs / v, trend, t) for t in tickers}
            except FileNotFoundError as e:
                print(f'skipped {v} {trend}: {e}')
                continue
            for t, f in files.items():
                p = pd.read_csv(f, parse_dates=['date']).set_index('date')
                sig = ts.in_window(p[['diff_p']].astype(int), trend)['diff_p']
                rows.append({'trend': trend, 'variant': v, 'ticker': t,
                             'gain': ts.single_stock(prices[t].loc[sig.index].values, sig.values),
                             **classification(p['diff'].values, p['diff_p'].values)})
    if not rows:
        sys.exit(f'no complete runs in {runs}')
    r = pd.DataFrame(rows)
    r.to_csv(runs / 'per_stock.csv', index=False, float_format='%.6f')
    s = r.groupby(['trend', 'variant'], sort=False)[METRICS].mean()
    s.to_csv(runs / 'summary.csv', float_format='%.6f')
    print(s.round(4).to_string())


if __name__ == '__main__':
    main()
