"""Tables of outputs/multi_portfolio_swing_results.tex from swing_per_stock.csv."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from multi_portfolio_tex_20261027 import SECTORS, DAYS  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'outputs' / 'multi_stock_portfolio_20261027' / 'swing_per_stock.csv'
ORDER = [('ARIMA', 'ARIMA'), ('Attention-CNN-LSTM', 'Attention-CNN-LSTM'), ('Bi-LSTM', 'Bi-LSTM'),
         ('CNN-LSTM', 'CNN-LSTM'), ('CNN-Seq2Seq', 'CNN-Seq2Seq'), ('Dilated CNN Seq2Seq', 'Dilated CNN Seq2Seq'),
         ('Ensemble', 'Ensemble'), ('GBTs (leak-free)', 'GBTs'), ('GRU-CNN', 'GRU-CNN'), ('LSTM', 'LSTM'),
         ('Multimodal', 'Multimodal'), ('Polarity', 'Polarity'), ('2D-CNN (best-of)', '\\textbf{2D-CNN (Proposed)}')]
MODELS = [m for m, _ in ORDER]
SHORT = {'Dilated CNN Seq2Seq': 'Dil. CNN-Seq2Seq', 'Attention-CNN-LSTM': 'Att.-CNN-LSTM',
         '2D-CNN (best-of)': '\\textbf{2D-CNN (Proposed)}'}


def fmt(v, best):
    s = f'{v:.2f}'
    if s in ('-0.00',):
        s = '0.00'
    return '\\textbf{' + s + '}' if abs(v - best) < 5e-3 else s


def summary_table(r):
    port = r[r.model != 'Buy and hold'].groupby(['model', 'trend', 'k']).gain.mean()
    cols = [(tr, k) for tr in ('uptrend', 'downtrend') for k in (1, 5, 10, 'avg')]
    val = {}
    for m in MODELS:
        for tr in ('uptrend', 'downtrend'):
            g = [port[(m, tr, k)] for k in (1, 5, 10)]
            val[(m, tr, 1)], val[(m, tr, 5)], val[(m, tr, 10)] = g
            val[(m, tr, 'avg')] = sum(g) / 3
    best = {c: max(val[(m,) + c] for m in MODELS) for c in cols}
    bh = r[r.model == 'Buy and hold'].groupby('trend').gain.mean()
    lines = ['\\begin{table*}', '\\color{brown}', '\\setlength{\\tabcolsep}{4pt}', '\\centering', '\\scriptsize',
             '\\begin{tabular}{l|llll|llll}',
             '\\textbf{Method} & \\textbf{Gain} & \\textbf{Gain} & \\textbf{Gain} & \\textbf{Avg} & \\textbf{Gain} & '
             '\\textbf{Gain} & \\textbf{Gain} & \\textbf{Avg} \\\\ & \\textbf{\\% (1)} & \\textbf{\\% (5)} & '
             '\\textbf{\\% (10)} & \\textbf{\\%} & \\textbf{\\% (1)} & \\textbf{\\% (5)} & \\textbf{\\% (10)} & '
             '\\textbf{\\%} \\\\', '\\hline']
    for m, name in ORDER:
        lines.append(name + ' & ' + ' & '.join(fmt(val[(m,) + c], best[c]) for c in cols) + ' \\\\')
    lines += ['\\hline',
              f'Buy and hold & NA & & & {bh["uptrend"]:.2f} & NA & & & {bh["downtrend"]:.2f} \\\\',
              '\\hline', '\\end{tabular}',
              '\\caption{Simulated portfolio gains (all 18 stocks) in Uptrend (left) and Downtrend (right) based on the '
              'Multi-Stock Swing Trading strategy: relative (percentage) with respect to the initial investment, with all '
              'models and different Max Shares configurations. The last column of each period gives the average gain of '
              'each model across the Max Shares configurations. GBTs: leak-free rerun. The best value in each column is '
              'in bold.}',
              '\\label{tab:portfolio-swing-all-stocks}', '\\end{table*}']
    return '\n'.join(lines), val, bh


def per_stock_table(r, trend):
    a, b, n = DAYS[trend]
    x = r[(r.trend == trend) & (r.model != 'Buy and hold')].groupby(['ticker', 'model']).gain.mean().unstack()
    bh = r[(r.trend == trend) & (r.model == 'Buy and hold')].set_index('ticker').gain
    cols = ['Buy and hold'] + MODELS
    lines = ['\\begin{table*}', '\\color{brown}', '\\centering', '\\scriptsize',
             '\\caption{Multi-Stock Swing Trading, ' + trend.replace('trend', 'trend') +
             f' period ({a} to {b}, {n} trading days): gain (\\%) of the sub-account of each stock '
             '(10,000, i.e.\\ one eighteenth of the budget), averaged over the Max Shares configurations 1, 5 and 10. '
             'The portfolio gain is the mean over the stocks. B\\&H: buy and hold. GBTs: leak-free rerun. '
             'The best model in each row is in bold.}',
             f'\\label{{tab:portfolio-swing-{trend}-per-stock}}', '\\setlength{\\tabcolsep}{3pt}',
             '\\begin{tabular}{ll' + 'r' * len(cols) + '}', '\\hline',
             'Sector & Stock & \\rotatebox{90}{B\\&H} & ' +
             ' & '.join('\\rotatebox{90}{' + SHORT.get(m, dict(ORDER)[m]) + '}' for m in MODELS) + ' \\\\', '\\hline']

    def row(vals):
        best = max(vals[m] for m in MODELS)
        return ' & '.join(f'{vals[c]:.1f}' if c == 'Buy and hold' else
                          (('\\textbf{%.1f}' % vals[c]) if round(vals[c], 1) == round(best, 1) else f'{vals[c]:.1f}')
                          for c in cols).replace('-0.0', '0.0')
    for sector, tickers in SECTORS:
        for i, t in enumerate(tickers):
            lead = f'\\multirow{{3}}{{*}}{{\\parbox{{2.2cm}}{{{sector}}}}}' if i == 0 else ''
            lines.append(f'{lead} & {t} & {row({**x.loc[t].to_dict(), "Buy and hold": bh[t]})} \\\\')
        lines.append('\\hline')
    mean = {**x.mean().to_dict(), 'Buy and hold': bh.mean()}
    lines += [f'\\multicolumn{{2}}{{l}}{{\\textbf{{Portfolio}}}} & {row(mean)} \\\\', '\\hline',
              '\\end{tabular}', '\\end{table*}']
    m = x.drop(columns=[c for c in x.columns if c not in MODELS])
    p = '2D-CNN (best-of)'
    print(trend, 'positive', (m[p] > 0).sum(), 'beats B&H', (m[p] > bh.reindex(m.index)).sum(),
          'best', (m.max(axis=1) - m[p] < 5e-3).sum())
    return '\n'.join(lines)


if __name__ == '__main__':
    r = pd.read_csv(SRC)
    t1, val, bh = summary_table(r)
    for tr in ('uptrend', 'downtrend'):
        print(tr, {m: round(val[(m, tr, 'avg')], 2) for m in MODELS}, 'B&H', round(bh[tr], 2))
    out = Path(sys.argv[1])
    out.write_text(t1 + '\n\n' + per_stock_table(r, 'uptrend') + '\n\n' + per_stock_table(r, 'downtrend') + '\n',
                   encoding='utf-8')
