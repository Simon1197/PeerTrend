"""Write the two equal-weight long tables of outputs/multi_portfolio_results.tex from
outputs/multi_stock_portfolio_20261027/ew_long_per_stock.csv and print the numbers
quoted in the text."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'outputs' / 'multi_stock_portfolio_20261027' / 'ew_long_per_stock.csv'
SECTORS = [('Communication Services', ['ATVI', 'GOOG', 'NFLX']),
           ('Consumer Discretionary', ['AMZN', 'EBAY', 'SBUX']),
           ('Information Technology', ['ADBE', 'IBM', 'NVDA']),
           ('Real Estate', ['AMT', 'PLD', 'VICI']),
           ('Financials', ['JPM', 'NDAQ', 'SCHW']),
           ('Health Care', ['JNJ', 'CVS', 'BIO'])]
COLS = [('Buy and hold', 'B\\&H'), ('2D-CNN (best-of)', '\\textbf{2D-CNN (Proposed)}'),
        ('LSTM', 'LSTM'), ('Bi-LSTM', 'Bi-LSTM'), ('CNN-LSTM', 'CNN-LSTM'), ('GRU-CNN', 'GRU-CNN'),
        ('CNN-Seq2Seq', 'CNN-Seq2Seq'), ('Dilated CNN Seq2Seq', 'Dil. CNN-Seq2Seq'),
        ('Attention-CNN-LSTM', 'Att.-CNN-LSTM'), ('Ensemble', 'Ensemble'), ('Multimodal', 'Multimodal'),
        ('ARIMA', 'ARIMA'), ('Polarity', 'Polarity'), ('GBTs (leak-free)', 'GBTs')]
MODELS = [c for c, _ in COLS[1:]]
DAYS = {'uptrend': ('2021-07-01', '2021-12-29', 118), 'downtrend': ('2022-01-03', '2022-09-19', 172)}


def cells(values, higher=True, digits=1):
    """Format a row; the best model (not buy and hold) is bold."""
    best = max(values[m] for m in MODELS) if higher else min(values[m] for m in MODELS)
    out = []
    for c, _ in COLS:
        s = f'{values[c]:.{digits}f}'
        if s.startswith('-') and float(s) == 0:
            s = s[1:]
        if c != 'Buy and hold' and round(values[c], digits) == round(best, digits):
            s = '\\textbf{' + s + '}'
        out.append(s)
    return ' & '.join(out)


def table(r, trend):
    up = trend == 'uptrend'
    a, b, n = DAYS[trend]
    x = r[(r.trend == trend) & (r.cost_bps == 0)]
    g = x.pivot(index='unit', columns='model', values='gain')
    lines = ['\\begin{table*}[t]', '\\color{brown}', '\\centering', '\\scriptsize',
             '\\caption{Equal-weight long strategy, ' + ('uptrend' if up else 'downtrend') +
             f' period ({a} to {b}, {n} trading days): return (\\%) per stock and of the 18-stock portfolio. '
             'Per stock, 10,000 is held in the stock on the days it is predicted to rise and in cash otherwise. '
             'Portfolio: one account of 180,000 that is split equally, at every close, among the stocks predicted to rise. '
             'Trades at the close, whole shares, no transaction costs unless stated. B\\&H: buy and hold. '
             'GBTs: leak-free rerun. '
             'The best model in each row is in bold.}',
             f'\\label{{tab:multi-portfolio-{trend}}}',
             '\\setlength{\\tabcolsep}{3pt}',
             '\\begin{tabular}{ll' + 'r' * len(COLS) + '}', '\\hline',
             'Sector & Stock & ' + ' & '.join(f'\\rotatebox{{90}}{{{h}}}' for _, h in COLS) + ' \\\\', '\\hline']
    for sector, tickers in SECTORS:
        for i, t in enumerate(tickers):
            lead = f'\\multirow{{3}}{{*}}{{\\parbox{{2.2cm}}{{{sector}}}}}' if i == 0 else ''
            lines.append(f'{lead} & {t} & {cells(g.loc[t])} \\\\')
        lines.append('\\hline')
    stocks = g.drop(index='Portfolio')
    lines.append(f'\\multicolumn{{2}}{{l}}{{Mean over stocks}} & {cells(stocks.mean())} \\\\')
    lines.append('\\hline')
    port = {c: r[(r.trend == trend) & (r.cost_bps == c) & (r.unit == 'Portfolio')].set_index('model') for c in (0, 10)}
    lines.append(f'\\multicolumn{{2}}{{l}}{{\\textbf{{Portfolio return}}}} & {cells(port[0].gain)} \\\\')
    lines.append(f'\\multicolumn{{2}}{{l}}{{Portfolio return, 10 bps costs}} & {cells(port[10].gain)} \\\\')
    lines.append(f'\\multicolumn{{2}}{{l}}{{Portfolio Sharpe ratio}} & {cells(port[0].sharpe, digits=2)} \\\\')
    lines.append(f'\\multicolumn{{2}}{{l}}{{Portfolio max.\\ drawdown}} & {cells(port[0].mdd)} \\\\')
    lines += ['\\hline', '\\end{tabular}', '\\end{table*}']
    return '\n'.join(lines)


def facts(r):
    for trend in DAYS:
        x = r[(r.trend == trend) & (r.cost_bps == 0) & (r.unit != 'Portfolio')].pivot(index='unit', columns='model', values='gain')
        bh = x['Buy and hold']
        for m in ('2D-CNN (best-of)',):
            others = MODELS
            top = (x[others].max(axis=1) - x[m] < 1e-9).sum()
            print(trend, m, 'beats B&H on', (x[m] > bh).sum(), '| best among baselines+itself on', top,
                  '| positive on', (x[m] > 0).sum())
        print(trend, 'positive B&H stocks', (bh > 0).sum())


if __name__ == '__main__':
    r = pd.read_csv(SRC)
    facts(r)
    out = Path(sys.argv[1])
    out.write_text(table(r, 'uptrend') + '\n\n' + table(r, 'downtrend') + '\n', encoding='utf-8')
    print('tables ->', out)
