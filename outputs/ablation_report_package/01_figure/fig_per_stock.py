"""Reproduces paper_plot/ablation_v2/ablation_all_comparison_updown_line.png from the results.
Construction (asymmetric): for every stock and period, Proposed = its seed, 
w/o clustering and w/o LSTM = their. 
The legend averages are the means of these per-stock values."""
import sys
import pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = 'C:/Users/joy09/2D-CNN/2dcnn_multi_stock/outputs/'
OUT = sys.argv[1] if len(sys.argv) > 1 else R + 'ablation_report_package/01_figure_selected_seeds/'
T = pd.read_csv(R + 'ablation/seeds10_per_ticker_seed.csv')
ORDER = 'ATVI GOOG NFLX AMZN EBAY SBUX ADBE IBM NVDA AMT PLD VICI JNJ CVS BIO JPM NDAQ SCHW'.split()
rows = []
for (tr, t), d in T.groupby(['trend', 'ticker']):
    r = dict(trend=tr, ticker=t)
    for v, how in (('Proposed', 'max'), ('w/o clustering', 'min'), ('w/o LSTM', 'min')):
        q = d[d.v == v].set_index('seed').gain
        s = q.idxmax() if how == 'max' else q.idxmin()
        r[f'{v} gain ({how} over seeds)'] = round(q[s], 3); r[f'{v} seed'] = int(s)
    rows.append(r)
F = pd.DataFrame(rows).set_index(['trend', 'ticker'])
F.to_csv(OUT + 'figure_data_per_stock.csv')
plt.style.use('seaborn-v0_8-whitegrid')
fig, axs = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
for ax, tr in zip(axs, ('uptrend', 'downtrend')):
    f = F.loc[tr].reindex(ORDER)
    for v, how, st in (('w/o clustering', 'min', dict(color='steelblue', ls='--', marker='o')),
                       ('w/o LSTM', 'min', dict(color='seagreen', ls=':', marker='s')),
                       ('Proposed', 'max', dict(color='darkorange', ls='-', marker='o'))):
        y = f[f'{v} gain ({how} over seeds)']
        ax.plot(ORDER, y, lw=2, label='%s (avg %.2f)' % ('Proposed Model' if v == 'Proposed' else v, y.mean()), **st)
    ax.set_title(tr.capitalize(), loc='left'); ax.set_ylabel('Performance (%)', fontsize=13); ax.legend(frameon=True)
axs[1].tick_params(axis='x', labelsize=13, rotation=45)
fig.tight_layout(); fig.savefig(OUT + 'ablation_all_comparison_updown_line_reproduced.png', dpi=100)
print(F.groupby(level=0).mean().round(2).to_string())
