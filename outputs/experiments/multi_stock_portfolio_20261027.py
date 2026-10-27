"""Multi-stock portfolio analysis: one shared account over the 18 stocks.

Conventions are those of the single-stock simulation (pf_rc.py / results_check.py):
  * the signal of decision day d is the prediction for the move d -> d+1, and the
    trade is executed at the close of day d;
  * 2D-CNN files are indexed by the decision day; the baseline files of the zip are
    indexed by the target day, so their signals are moved back one trading day
    (the 'aligned' convention of the single-stock tables);
  * initial capital 18 x 10,000 = 180,000, i.e. the capital of the 18 single-stock
    accounts pooled into one.

Strategies
  share_rule  the single-stock buy_stock rule applied to every stock from one shared
              cash pool: predicted up -> buy up to k shares, predicted down -> sell up
              to k shares, k in {1, 5, 10}, force-buy on the first day or not (6 runs,
              averaged as in the single-stock tables). Sells are executed before buys;
              a buy is only filled for the whole shares the remaining cash can pay for.
              As in buy_stock, the last day is not traded and the inventory is
              liquidated at the close of the second-to-last day.
  ew_long     every day, equal weights over the stocks predicted up, cash otherwise.
  topk_3/5    every day, equal weights over the k stocks with the highest predicted
              probability (score-based models only).
  buy_hold    equal capital in every stock on the first day, held to the last day.
All positions are whole shares and the cash balance is checked after every day.
"""
import glob
import io
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs' / 'multi_stock_portfolio_20261027'
ZIP = ROOT / 'outputs' / '2d-CNN_output-20261014T023638Z-1-001.zip'
BEST = ROOT / 'outputs' / 'stock_info' / '2dcnn'
NEW = ROOT / 'outputs' / 'archive' / 'stock_info_2dcnn_pre_best_of_old_new_20261022'
GBT = ROOT / 'outputs' / 'gbt_leakfree_20261027' / 'predictions'
TICKERS = 'ATVI GOOG NFLX AMZN EBAY SBUX ADBE IBM NVDA AMT PLD VICI JNJ CVS BIO JPM NDAQ SCHW'.split()
WIN = {'uptrend': ('2021-07-01', '2021-12-31'), 'downtrend': ('2022-01-03', '2022-09-20')}
CAPITAL_PER_STOCK = 10000.0
COSTS_BPS = (0, 10)
ZIP_MODELS = {'LSTM': 'LSTM Predictions', 'Bi-LSTM': 'Bi-LSTM', 'CNN-LSTM': 'CNN-LSTM',
              'GRU-CNN': 'GRU-CNN', 'CNN-Seq2Seq': 'CNN-Seq2Seq', 'Dilated CNN Seq2Seq': 'Dilated CNN Seq2Seq',
              'Attention-CNN-LSTM': 'Attention-CNN-LSTM', 'Ensemble': 'ensemble_model',
              'Multimodal': 'multimodal Predictions', 'Polarity': 'Polarity Predictions', 'ARIMA': 'Arima Predictions'}
ZIP_SCORES = {'LSTM': 'predictionsProbLSTM', 'Polarity': 'Polarity Scores'}

sys.path.insert(0, str(ROOT / 'outputs' / 'ablation_report_package' / '03_scripts'))
import pf_rc  # noqa: E402


# ---------------------------------------------------------------- data

def prices():
    frames = {}
    for t in TICKERS:
        f = max(glob.glob(str(ROOT / f'data/new/stocks/{t}/stocks_ts_{t}_*.csv')), key=os.path.getsize)
        d = pd.read_csv(f, encoding='utf-8-sig')
        d['date'] = pd.to_datetime(d['date'])
        frames[t] = d.drop_duplicates('date').set_index('date')['close']
    return pd.DataFrame(frames).sort_index()


def prev_day(dates, calendar):
    """Map target days to the trading day before them (the decision day)."""
    pos = calendar.get_indexer(dates)
    assert (pos > 0).all()
    return calendar[pos - 1]


def load_signals(px):
    """signals[model][trend] = (sig, score) DataFrames indexed by decision day."""
    cal = px.index
    z = zipfile.ZipFile(ZIP)
    out = {}
    for trend in WIN:
        per = {}
        for label, folder in (('2D-CNN (best-of)', BEST), ('2D-CNN (all new)', NEW)):
            sig, score = {}, {}
            for t in TICKERS:
                d = pd.read_csv(folder / f'{trend}_stackModelTrain_{t.lower()}.csv')
                idx = pd.to_datetime(d['date'])
                sig[t] = pd.Series(d['diff_p'].astype(int).values, idx)
                score[t] = pd.Series(d['predicted_CNN'].astype(float).values, idx)
            per[label] = (pd.DataFrame(sig), pd.DataFrame(score))
        merged = {t: pd.read_csv(io.BytesIO(z.read(f'2d-CNN_output/merge/{t.lower()}_{trend}_prediction_.csv')))
                  for t in TICKERS}
        for label, col in ZIP_MODELS.items():
            sig, score = {}, {}
            for t, d in merged.items():
                idx = prev_day(pd.to_datetime(d['date']), cal)
                sig[t] = pd.Series(d[col].astype(int).values, idx)
                if label in ZIP_SCORES:
                    score[t] = pd.Series(d[ZIP_SCORES[label]].astype(float).values, idx)
            per[label] = (pd.DataFrame(sig), pd.DataFrame(score) if score else None)
        sig, score = {}, {}
        for t in TICKERS:
            d = pd.read_csv(GBT / f'{t.lower()}_{trend}.csv')
            idx = prev_day(pd.to_datetime(d['target_date']), cal)
            sig[t] = pd.Series(d['gbt_pred'].astype(int).values, idx)
            score[t] = pd.Series(d['gbt_prob_up'].astype(float).values, idx)
        per['GBTs (leak-free)'] = (pd.DataFrame(sig), pd.DataFrame(score))
        out[trend] = per
    return out


# ---------------------------------------------------------------- engines

def share_rule(px, sig, score, k, force_buy, cost, capital):
    """buy_stock of the single-stock simulation, run on one shared cash pool."""
    P, S = px.values, sig.values
    n, m = P.shape
    order_score = score.values if score is not None else None
    cash, inv = capital, np.zeros(m, dtype=int)
    equity, binds, fees, min_cash = [], 0, 0.0, capital
    for i in range(n - 1):
        state = S[i].copy()
        if force_buy and i == 0:
            state[:] = 1
        for j in np.where(state == 0)[0]:
            if inv[j] > 0:
                q = min(k, inv[j])
                cash += q * P[i, j] * (1 - cost)
                fees += q * P[i, j] * cost
                inv[j] -= q
        buys = np.where(state == 1)[0]
        if order_score is not None:
            buys = buys[np.argsort(-order_score[i, buys], kind='stable')]
        for j in buys:
            afford = int(cash // (P[i, j] * (1 + cost)))
            if afford < k:
                binds += 1
            q = min(k, afford)
            if q >= 1:
                cash -= q * P[i, j] * (1 + cost)
                fees += q * P[i, j] * cost
                inv[j] += q
        assert cash >= -1e-6, cash
        min_cash = min(min_cash, cash)
        equity.append(cash + inv @ P[i])
    last = n - 2  # buy_stock liquidates at real_movement[i] with i = n - 2
    proceeds = inv @ P[last]
    cash += proceeds * (1 - cost)
    fees += proceeds * cost
    equity.append(cash)
    return np.array(equity), dict(cash_bound_orders=binds, fees=fees, min_cash=min_cash)


def share_rule_separate(px, sig, k, force_buy, cost):
    """Reference: 18 separate 10,000 accounts (the single-stock setting) on the same days."""
    eqs, binds = [], 0
    for t in px.columns:
        eq, info = share_rule(px[[t]], sig[[t]], None, k, force_buy, cost, CAPITAL_PER_STOCK)
        eqs.append(eq)
        binds += info['cash_bound_orders']
    return np.sum(eqs, axis=0), dict(cash_bound_orders=binds)


def weights_engine(px, weights, cost, capital):
    """Daily rebalancing to target weights at the close, whole shares only."""
    P, W = px.values, weights.values
    n, m = P.shape
    cash, inv = capital, np.zeros(m, dtype=int)
    equity, traded, fees, min_cash = [], 0.0, 0.0, capital
    for i in range(n):
        value = cash + inv @ P[i]
        equity.append(value)
        target = np.zeros(m, dtype=int) if i == n - 1 else \
            np.floor(W[i] * value / (P[i] * (1 + cost))).astype(int)
        delta = target - inv
        sells, buys = np.clip(-delta, 0, None), np.clip(delta, 0, None)
        cash += sells @ P[i] * (1 - cost)
        need = buys @ P[i] * (1 + cost)
        if need > cash:  # selling fees can leave slightly less cash than the targets assume
            buys = np.floor(buys * cash / need).astype(int)
            target = inv + buys - sells
        cash -= buys @ P[i] * (1 + cost)
        fees += (sells + buys) @ P[i] * cost
        traded += (sells + buys) @ P[i]
        inv = target
        assert cash >= -1e-6, (i, cash)
        min_cash = min(min_cash, cash)
    equity[-1] = cash
    return np.array(equity), dict(turnover=traded / np.mean(equity), fees=fees, min_cash=min_cash)


def stats(equity, capital):
    r = np.diff(equity) / equity[:-1]
    peak = np.maximum.accumulate(equity)
    return dict(gain=(equity[-1] - capital) / capital * 100,
                sharpe=r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan,
                mdd=((equity - peak) / peak).min() * 100)


# ---------------------------------------------------------------- checks

def check_against_single_stock(px):
    """With one stock and 10,000 the share_rule engine must reproduce pf_rc.run."""
    worst = 0.0
    for trend, (s, e) in WIN.items():
        for t in TICKERS:
            path = BEST / f'{trend}_stackModelTrain_{t.lower()}.csv'
            ref = pf_rc.run(str(path), t.lower(), trend)
            d = pd.read_csv(path)
            d['date'] = pd.to_datetime(d['date'])
            p = px[[t]].loc[(px.index >= s) & (px.index < e)]
            sig = d.set_index('date')[['diff_p']].astype(int).reindex(p.index).dropna().astype(int)
            p = p.loc[sig.index]
            sig.columns = [t]
            for fb in (True, False):
                for k in (1, 5, 10):
                    eq, _ = share_rule(p, sig, None, k, fb, 0.0, CAPITAL_PER_STOCK)
                    mine = (eq[-1] - CAPITAL_PER_STOCK) / CAPITAL_PER_STOCK * 100
                    worst = max(worst, abs(mine - ref[f'{"force" if fb else "noforce"}_{k}']))
    print(f'single-stock check: max |difference| to pf_rc = {worst:.2e} percentage points')
    assert worst < 1e-8


# ---------------------------------------------------------------- main

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    px_all = prices()
    check_against_single_stock(px_all)
    signals = load_signals(px_all)
    capital = CAPITAL_PER_STOCK * len(TICKERS)
    rows, curves, days = [], {}, {}
    for trend, per in signals.items():
        common = None
        for sig, _ in per.values():
            ok = sig.dropna().index
            common = ok if common is None else common.intersection(ok)
        common = common.intersection(px_all.dropna().index).sort_values()
        days[trend] = (common[0].date(), common[-1].date(), len(common))
        px = px_all.loc[common, TICKERS]
        for cost_bps in COSTS_BPS:
            cost = cost_bps / 1e4
            # buy_hold of the single-stock tables for every stock, 10,000 each
            shares = np.floor(CAPITAL_PER_STOCK / (px.values[0] * (1 + cost)))
            cash = capital - shares @ px.values[0] * (1 + cost)
            bh_eq = cash + px.values @ shares
            bh_eq[-1] = cash + shares @ px.values[-1] * (1 - cost)
            rows.append(dict(trend=trend, cost_bps=cost_bps, model='Buy and hold', strategy='buy_hold',
                             **stats(bh_eq, capital)))
            curves[(trend, cost_bps, 'Buy and hold', 'buy_hold')] = bh_eq
            for model, (sig, score) in per.items():
                sig = sig.loc[common, TICKERS].astype(int)
                sc = score.loc[common, TICKERS] if score is not None else None
                runs = []
                for fb in (True, False):
                    for k in (1, 5, 10):
                        eq, info = share_rule(px, sig, sc, k, fb, cost, capital)
                        runs.append((stats(eq, capital), info, eq))
                rows.append(dict(trend=trend, cost_bps=cost_bps, model=model, strategy='share_rule (mean of 6)',
                                 **{key: np.mean([r[0][key] for r in runs]) for key in ('gain', 'sharpe', 'mdd')},
                                 cash_bound_orders=np.mean([r[1]['cash_bound_orders'] for r in runs]),
                                 fees=np.mean([r[1]['fees'] for r in runs]),
                                 min_cash=np.min([r[1]['min_cash'] for r in runs])))
                sep = [share_rule_separate(px, sig, k, fb, cost) for fb in (True, False) for k in (1, 5, 10)]
                rows.append(dict(trend=trend, cost_bps=cost_bps, model=model,
                                 strategy='share_rule separate accounts (mean of 6)',
                                 **{key: np.mean([stats(e, capital)[key] for e, _ in sep]) for key in ('gain', 'sharpe', 'mdd')},
                                 cash_bound_orders=np.mean([i['cash_bound_orders'] for _, i in sep])))
                curves[(trend, cost_bps, model, 'share_rule (mean of 6)')] = np.mean([r[2] for r in runs], axis=0)
                for fb in (True, False):
                    for k in (1, 5, 10):
                        r = runs[(0 if fb else 3) + (1, 5, 10).index(k)]
                        rows.append(dict(trend=trend, cost_bps=cost_bps, model=model,
                                         strategy=f'share_rule k={k} force_buy={fb}', **r[0], **r[1]))
                n_up = sig.sum(axis=1).replace(0, np.nan)
                w = sig.div(n_up, axis=0).fillna(0.0)
                eq, info = weights_engine(px, w, cost, capital)
                rows.append(dict(trend=trend, cost_bps=cost_bps, model=model, strategy='ew_long',
                                 **stats(eq, capital), **info, mean_names_held=sig.sum(axis=1).mean()))
                curves[(trend, cost_bps, model, 'ew_long')] = eq
                if sc is not None:
                    for top in (3, 5):
                        rank = sc.rank(axis=1, ascending=False, method='first')
                        w = (rank <= top).astype(float) / top
                        eq, info = weights_engine(px, w, cost, capital)
                        rows.append(dict(trend=trend, cost_bps=cost_bps, model=model, strategy=f'topk_{top}',
                                         **stats(eq, capital), **info,
                                         score_std=float(sc.std().median())))
                        curves[(trend, cost_bps, model, f'topk_{top}')] = eq
    res = pd.DataFrame(rows)
    res.to_csv(OUT / 'portfolio_results.csv', index=False, float_format='%.4f')
    eq_rows = []
    for (trend, cost_bps, model, strategy), eq in curves.items():
        for i, v in enumerate(eq):
            eq_rows.append((trend, cost_bps, model, strategy, i, v))
    pd.DataFrame(eq_rows, columns=['trend', 'cost_bps', 'model', 'strategy', 'day', 'equity']) \
        .to_csv(OUT / 'equity_curves.csv', index=False, float_format='%.2f')
    for trend, (a, b, n) in days.items():
        print(f'{trend}: {n} common decision days, {a} to {b}')
    show = res[~res.strategy.str.startswith('share_rule k=')]
    for cost_bps in COSTS_BPS:
        print(f'\n=== cost {cost_bps} bps ===')
        print(show[show.cost_bps == cost_bps].pivot_table(index=['model'], columns=['trend', 'strategy'],
                                                         values='gain').round(2).to_string())


if __name__ == '__main__':
    main()
