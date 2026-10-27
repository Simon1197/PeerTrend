"""Replace the GBTs rows of outputs/additional_metrics with the leak-free rerun
(outputs/gbt_leakfree_20261027/metrics_per_stock.csv) and add a Persistence row
(predict yesterday's direction) to every stock block.

Column convention of that table: ROC-AUC from predicted probabilities where a
model outputs them (2D-CNN, leak-free GBTs), else from 0/1 predictions; Brier
from 0/1 predictions (= 1 - DA)."""
import os
import re

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(HERE, '..'))
BS = chr(92)

m = pd.read_csv(os.path.join(OUT, 'gbt_leakfree_20261027', 'metrics_per_stock.csv'))


def row(name, tk):
    cells = []
    for trend in ('uptrend', 'downtrend'):
        r = m[(m.model == name) & (m.ticker == tk) & (m.trend == trend)].iloc[0]
        cells += [r.BA, r.MCC, r.AUC, r.Brier_hard, r.DA]
    return ' & '.join(f'{v:.2f}' for v in cells)


path = os.path.join(OUT, 'additional_metrics')
lines = open(path, encoding='utf-8').read().split('\n')
out, stock = [], None
for line in lines:
    hit = re.search(r'textbf\{([A-Z]+)\}\}\}\}', line)
    if hit:
        stock = hit.group(1)
        line = line.replace('multirow{14}', 'multirow{15}')
    if stock and line.lstrip().startswith('& GBTs &'):
        line = f'& GBTs & {row("GBTs (leak-free)", stock)} {BS}{BS}'
    out.append(line)
    if stock and line.lstrip().startswith('& Polarity &'):
        out.append(f'& Persistence & {row("Persistence", stock)} {BS}{BS}')

text = '\n'.join(out)
old_cap = 'DA: Directional Accuracy. Left columns: Uptrend period, Right columns: Downtrend period.}'
new_cap = ('DA: Directional Accuracy. Left columns: Uptrend period, Right columns: Downtrend period. '
           'GBTs: leak-free walk-forward rerun. Persistence: predicts the previous day' + "'" + 's direction. '
           'ROC-AUC is computed from predicted probabilities for 2D-CNN and GBTs and from predicted '
           'directions for the other methods (where it equals BA); Brier is computed from predicted '
           'directions (= 1 - DA).}')
assert text.count(old_cap) == 5
text = text.replace(old_cap, new_cap)
open(path, 'w', encoding='utf-8').write(text)
print('GBTs rows:', text.count('& GBTs &'), 'Persistence rows:', text.count('& Persistence &'))
