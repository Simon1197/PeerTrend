"""Rerun the GBT baseline with the leak-free run_gbt from baseline/baseline.py
on the paper's test dates (the merge files in the 2d-CNN_output zip), and score
the naive persistence rule (predict yesterday's direction) on the same rows.

The functions are loaded from baseline.py's source so the reported numbers come
from exactly that code, without importing its TensorFlow dependencies.
Usage: python rerun_gbt_leakfree_20261027.py"""
import ast, glob, io, os, zipfile
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (balanced_accuracy_score, brier_score_loss, f1_score,
                             matthews_corrcoef, roc_auc_score)

HERE   = os.path.dirname(os.path.abspath(__file__))
REPO   = os.path.abspath(os.path.join(HERE, '..', '..'))
ZIP    = os.path.join(REPO, 'outputs', '2d-CNN_output-20261014T023638Z-1-001.zip')
STOCKS = os.path.join(REPO, 'data', 'new', 'stocks')
OUT    = os.path.join(REPO, 'outputs', 'gbt_leakfree_20261027')
os.makedirs(os.path.join(OUT, 'predictions'), exist_ok=True)

src  = open(os.path.join(REPO, 'baseline', 'baseline.py'), encoding='utf-8').read()
tree = ast.parse(src)
keep = [n for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name in ('gbt_features', 'run_gbt'))
        or (isinstance(n, ast.Assign) and any(getattr(t, 'id', '') == 'GBT_TRAIN_WINDOW' for t in n.targets))]
ns = {'np': np, 'pd': pd, 'GradientBoostingClassifier': GradientBoostingClassifier,
      '_env': lambda k, d: d}
exec(compile(ast.Module(body=keep, type_ignores=[]), 'baseline.py', 'exec'), ns)
run_gbt = ns['run_gbt']


def load_stock(ticker):
    # same cleaning as baseline.load_stock
    df = pd.read_csv(glob.glob(os.path.join(STOCKS, ticker, f'stocks_ts_{ticker}_*.csv'))[0],
                     encoding='utf-8-sig')
    df['date'] = pd.to_datetime(df['date'])
    df = df.drop(columns=[c for c in ['symbol', 'NextDayClose', 'NextDayTrend',
                                      'PrevDayTrend', 'splits'] if c in df.columns])
    return df.dropna().drop(columns=['PrevDayClose']).sort_values('date').reset_index(drop=True)


def metrics(y, pred, prob=None):
    r = dict(F1=f1_score(y, pred, average='macro'), BA=balanced_accuracy_score(y, pred),
             MCC=matthews_corrcoef(y, pred), DA=np.mean(y == pred),
             Brier_hard=np.mean(y != pred))
    r['AUC'] = roc_auc_score(y, prob) if prob is not None else r['BA']
    r['Brier_prob'] = brier_score_loss(y, prob) if prob is not None else np.nan
    return r


rows = []
z = zipfile.ZipFile(ZIP)
for f in sorted(n for n in z.namelist() if '/merge/' in n and n.endswith('.csv')):
    tk, trend = os.path.basename(f).split('_')[:2]
    tk = tk.upper()
    m = pd.read_csv(io.BytesIO(z.read(f)))
    dates = pd.to_datetime(m['date'])
    stock = load_stock(tk)
    close = stock.set_index('date')['close']
    prev  = close.shift(1)
    y     = (close > prev).astype(int).loc[dates].to_numpy()
    assert (y == m['Ground Truth_x'].to_numpy()).all(), (tk, trend)
    persist = (prev > prev.shift(1)).astype(int).loc[dates].to_numpy()

    pred, prob = run_gbt(stock, dates)
    pd.DataFrame({'target_date': dates, 'ground_truth': y, 'gbt_pred': pred,
                  'gbt_prob_up': prob, 'persistence_pred': persist}).to_csv(
        os.path.join(OUT, 'predictions', f'{tk.lower()}_{trend}.csv'), index=False)
    for model, p, s in (('GBTs (leak-free)', pred, prob), ('Persistence', persist, None),
                        ('GBTs (paper)', m['GBTsPreds'].to_numpy(), None)):
        rows.append(dict(model=model, ticker=tk, trend=trend, n=len(y), **metrics(y, p, s)))
    print(tk, trend, {r['model']: round(r['BA'], 3) for r in rows[-3:]}, flush=True)

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, 'metrics_per_stock.csv'), index=False)
cols = ['F1', 'BA', 'MCC', 'DA', 'AUC', 'Brier_prob', 'Brier_hard']
print(res.groupby(['model', 'trend'])[cols].mean().round(4).to_string())
print(res.groupby('model')[cols].mean().round(4).to_string())
