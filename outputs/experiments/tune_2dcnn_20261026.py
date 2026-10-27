"""2D-CNN hyperparameter tuning without test-period data (2026-10-26).

Stage A -- structure, scored on the last 15% of the Phase 1 data
           (CNN2D_TUNE=phase1): LSTM layout x LSTM units x input window x
           Phase 1 learning rate.
Stage B -- daily fine-tuning window, scored by running Phase 2 over the 3
           months before the warm-up end (CNN2D_TUNE=gap), using the Stage A
           winner of the same trend.

Each trend is tuned on its own. Selection metric: mean AUC over the 18
tickers and 3 seeds (ties broken by BA). Re-running skips finished runs.

    python outputs/experiments/tune_2dcnn_20261026.py
"""
import itertools
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from sklearn import metrics

BASE = Path(__file__).resolve().parents[2]
ROOT = BASE / 'outputs' / 'tuning_2dcnn_20261026'
PY = r'C:\Users\joy09\miniconda3\envs\2d-cnn\python.exe'
SCRIPT = BASE / 'multi_stock_d2-3-2_newtickers.py'
WORKERS = 4

GROUPS = {
    'g1': 'adbe,ibm',
    'g2': 'pld,vici',
    'g3': 'atvi,goog,nflx,amzn,ebay,sbux,jpm,ndaq,schw,bio,jnj,cvs,nvda,amt',
}
TRENDS = ['downtrend', 'uptrend']
SEEDS = [1, 2, 3]
GRID_A = {
    'arch': ['time', 'chunk'],
    'units': [32, 64, 128],
    'window': [20, 40, 60],
    'lr': ['0.001', '0.01'],
}
GRID_B = ['expanding', 30, 60, 90, 120, 240, 365]


def run(out_dir: Path, env_extra: dict, tickers: str, trend: str, done_file: Path):
    if done_file.exists():
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUTF8='1', CNN2D_OUT_DIR=str(out_dir), **env_extra)
    with open(out_dir / 'log.txt', 'w', encoding='utf-8') as log:
        rc = subprocess.run([PY, str(SCRIPT), tickers, trend], env=env, cwd=BASE,
                            stdout=log, stderr=subprocess.STDOUT).returncode
    print(f'{"OK " if rc == 0 else "FAIL"} {out_dir.relative_to(ROOT)}', flush=True)


def cfg_a_name(c):
    return f"{c['arch']}_u{c['units']}_w{c['window']}_lr{c['lr']}"


def stage_a():
    jobs = []
    for trend, (g, tk), seed, vals in itertools.product(
            TRENDS, GROUPS.items(), SEEDS, itertools.product(*GRID_A.values())):
        c = dict(zip(GRID_A, vals))
        out = ROOT / 'stageA' / trend / cfg_a_name(c) / f'{g}_s{seed}'
        env = {'CNN2D_TUNE': 'phase1', 'CNN2D_SEED': str(seed), 'CNN2D_LSTM_ARCH': c['arch'],
               'CNN2D_LSTM_UNITS': str(c['units']), 'CNN2D_WINDOW': str(c['window']),
               'CNN2D_PHASE1_LR': c['lr']}
        jobs.append((out, env, tk, trend, out / f'tune_phase1_{trend}.json'))
    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(lambda j: run(*j), jobs))

    rows = []
    for f in (ROOT / 'stageA').glob('*/*/*/tune_phase1_*.json'):
        trend, cfg, gs = f.parts[-4], f.parts[-3], f.parts[-2]
        for t, m in json.loads(f.read_text())['tickers'].items():
            rows.append({'trend': trend, 'config': cfg, 'group': gs.split('_')[0],
                         'seed': int(gs.split('_s')[1]), 'ticker': t, **m})
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / 'stageA_per_ticker_seed.csv', index=False)
    summ = (df.groupby(['trend', 'config'])[['AUC', 'BA', 'DA', 'BCE', 'pred_up']].mean()
              .join(df.groupby(['trend', 'config']).size().rename('n'))
              .reset_index().sort_values(['trend', 'AUC', 'BA'], ascending=[True, False, False]))
    summ.to_csv(ROOT / 'stageA_summary.csv', index=False)
    return {t: summ[summ.trend == t].iloc[0]['config'] for t in TRENDS}


def gap_metrics(out_dir: Path, trend: str):
    rows = []
    for f in out_dir.glob(f'{trend}_stackModelTrain_*.csv'):
        x = pd.read_csv(f)
        rows.append({'ticker': f.stem.split('_')[-1],
                     'DA': metrics.accuracy_score(x['diff'], x['diff_p']),
                     'BA': metrics.balanced_accuracy_score(x['diff'], x['diff_p']),
                     'AUC': metrics.roc_auc_score(x['diff'], x['predictionsProbCNN']),
                     'pred_up': x['diff_p'].mean(), 'days': len(x)})
    return rows


def stage_b(best_a):
    jobs = []
    for trend, (g, tk), seed, win in itertools.product(TRENDS, GROUPS.items(), SEEDS, GRID_B):
        arch, units, window, lr = best_a[trend].split('_')
        out = ROOT / 'stageB' / trend / f'win_{win}' / f'{g}_s{seed}'
        env = {'CNN2D_TUNE': 'gap', 'CNN2D_SEED': str(seed), 'CNN2D_LSTM_ARCH': arch,
               'CNN2D_LSTM_UNITS': units[1:], 'CNN2D_WINDOW': window[1:],
               'CNN2D_PHASE1_LR': lr[2:]}
        if win != 'expanding':
            env['CNN2D_ROLL_WINDOW'] = str(win)
        last = GROUPS[g].split(',')[-1]
        jobs.append((out, env, tk, trend, out / f'{trend}_stackModelTrain_{last}.csv'))
    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(lambda j: run(*j), jobs))

    rows = []
    for d in (ROOT / 'stageB').glob('*/*/*'):
        trend, win, gs = d.parts[-3], d.parts[-2], d.parts[-1]
        for r in gap_metrics(d, trend):
            rows.append({'trend': trend, 'window': win[4:], 'group': gs.split('_')[0],
                         'seed': int(gs.split('_s')[1]), **r})
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / 'stageB_per_ticker_seed.csv', index=False)
    summ = (df.groupby(['trend', 'window'])[['AUC', 'BA', 'DA', 'pred_up']].mean()
              .join(df.groupby(['trend', 'window']).size().rename('n'))
              .reset_index().sort_values(['trend', 'AUC', 'BA'], ascending=[True, False, False]))
    summ.to_csv(ROOT / 'stageB_summary.csv', index=False)
    return {t: summ[summ.trend == t].iloc[0]['window'] for t in TRENDS}


if __name__ == '__main__':
    best_a = stage_a()
    print('Stage A best:', best_a, flush=True)
    best_b = stage_b(best_a)
    print('Stage B best:', best_b, flush=True)
    (ROOT / 'selected.json').write_text(json.dumps({'stageA': best_a, 'stageB': best_b}, indent=1))
