"""baseline.py — single entry point for ALL baseline models.

Model registry (news column = whether the model consumes news-derived data):

  name                 news  output
  bilstm               no    baseline_nn/  (tag baseline_new_bilstm)
  cnn_seq2seq          no    baseline_nn/
  attention            no    baseline_nn/
  dilated_cnn_seq2seq  no    baseline_nn/
  cnn_lstm             no    baseline_nn/
  gru_cnn              no    baseline_nn/
  lstm                 no    baseline_text/ (legacy tag baseline_text_lstm)
  arima                no    baseline_text/
  gbt                  no    baseline_text/
  ensemble             no    baseline_nn/  majority vote (>=3/6) over the six
                             NN prediction CSVs; pure post-processing
  polarity             YES   baseline_text/ needs textPolarity.csv (regenerate
                             with generate_textpolarity.py after news updates)
  gcn                  YES*  runs gcn_lstm_withoutbert.py as a subprocess.
                             *no BERT, but its word-frequency graph is built
                             from news titles; without the news file it runs
                             with an empty-title fallback (degenerate graph)
  2dcnn                no*   runs multi_stock_d2-3-2_newtickers.py as a
                             subprocess. *reads textPolarity.csv when present;
                             falls back to a neutral date-only stub without it

The legacy baseline_text_* / baseline_new_* output tags are kept so
gen_table.py / gen_four_figures.py and existing result CSVs keep working.
Defaults come from experiment.env; CLI flags override.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # single GPU
import argparse
import subprocess
import sys
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import classification_report
from statsmodels.tsa.arima.model import ARIMA

BASE_DIR    = Path(__file__).resolve().parent
STOCKS_ROOT = BASE_DIR / 'data' / 'new' / 'stocks'
NEWS_ROOT   = BASE_DIR / 'data' / 'new' / 'news'
OUT_DIR     = BASE_DIR / 'outputs' / 'stock_info' / 'baseline_nn'
OUT_DIR_CLASSICAL = BASE_DIR / 'outputs' / 'stock_info' / 'baseline_text'
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR_CLASSICAL.mkdir(parents=True, exist_ok=True)

NN_MODELS        = ('bilstm', 'cnn_seq2seq', 'attention', 'dilated_cnn_seq2seq',
                    'cnn_lstm', 'gru_cnn')
CLASSICAL_MODELS = ('lstm', 'arima', 'gbt')
ALL_MODELS       = NN_MODELS + CLASSICAL_MODELS + ('ensemble', 'polarity',
                                                   'gcn', '2dcnn')


def _env(key: str, default: str) -> str:
    """Read KEY=VALUE from experiment.env (single source of truth)."""
    path = BASE_DIR / 'experiment.env'
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line.startswith(f'{key}='):
                return line.split('=', 1)[1].strip().strip('"')
    return default


SPLIT_DATE    = _env('SPLIT_DATE', '2024-07-01')
UPTREND_START = _env('UPTREND_START', '2022-09-21')
N_WARMUP      = int(_env('BASELINE_N_WARMUP', '22'))
FOLD_EPOCHS   = int(_env('BASELINE_FOLD_EPOCHS', '1'))

from keras.models import Sequential, Model
from keras.layers import (Dense, LSTM, Dropout, Input, Bidirectional,
                          Conv1D, MaxPooling1D, RepeatVector, TimeDistributed,
                          BatchNormalization, GRU, GlobalMaxPooling1D)
from tensorflow.keras.layers import Attention
from tensorflow.keras.callbacks import EarlyStopping


def build_models(n_features):
    m1 = Sequential([
        LSTM(64, return_sequences=True, input_shape=(None, n_features)),
        Bidirectional(LSTM(32, dropout=0.8)),
        Dense(1, activation='sigmoid'),
    ])
    enc2 = Sequential([
        Conv1D(32, 1, activation='relu', input_shape=(None, n_features)),
        MaxPooling1D(1, 1), LSTM(32, return_sequences=False), Dropout(0.8),
        RepeatVector(1),
    ])
    dec2 = Sequential([
        Conv1D(32, 1, activation='relu', input_shape=(None, 32)),
        MaxPooling1D(1, 1), LSTM(32, return_sequences=False), Dropout(0.8),
        Dense(1, activation='sigmoid'),
    ])
    m2 = Sequential([enc2, dec2])
    inp3 = Input(shape=(None, n_features))
    enc3 = Conv1D(32, 1, activation='relu')(inp3)
    enc3 = MaxPooling1D(1, 1)(enc3)
    enc3 = LSTM(32, return_sequences=True)(enc3)
    enc3 = Dropout(0.8)(enc3)
    att3 = Attention()([enc3, enc3])
    mrg3 = tf.keras.layers.Concatenate(axis=-1)([enc3, att3])
    dec3 = Conv1D(32, 1, activation='relu')(mrg3)
    dec3 = MaxPooling1D(1, 1)(dec3)
    dec3 = LSTM(32, return_sequences=False)(dec3)
    dec3 = Dropout(0.8)(dec3)
    out3 = Dense(1, activation='sigmoid')(dec3)
    m3   = Model(inp3, out3)
    enc4 = Sequential([
        Conv1D(32, 1, activation='relu', input_shape=(None, n_features)),
        MaxPooling1D(1, 1), LSTM(32, return_sequences=False), Dropout(0.8),
        RepeatVector(1),
    ])
    dec4 = Sequential([
        Conv1D(32, 1, activation='relu', dilation_rate=2, input_shape=(None, 32)),
        MaxPooling1D(1, 1), LSTM(32, return_sequences=False), Dropout(0.8),
        Dense(1, activation='sigmoid'),
    ])
    m4 = Sequential([enc4, dec4])
    m5 = Sequential([
        Conv1D(32, 1, strides=1, activation='relu', input_shape=(None, n_features)),
        LSTM(32, activation='tanh', return_sequences=False),
        BatchNormalization(), Dropout(0.2),
        Dense(1, activation='sigmoid'),
    ])
    m6 = Sequential([
        GRU(32, activation='tanh', return_sequences=True, input_shape=(None, n_features)),
        Conv1D(32, 1, strides=1, activation='relu'),
        GlobalMaxPooling1D(), BatchNormalization(),
        Dense(10, activation='relu'), Dropout(0.2),
        Dense(1, activation='sigmoid'),
    ])
    for m in [m1, m2, m3, m4, m5, m6]:
        m.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    return list(zip(NN_MODELS, [m1, m2, m3, m4, m5, m6]))


def load_stock(ticker):
    d = STOCKS_ROOT / ticker
    csvs = sorted(d.glob(f'stocks_ts_{ticker}_*.csv'))
    if not csvs:
        raise FileNotFoundError(ticker)
    df = pd.read_csv(csvs[0], encoding='utf-8-sig')
    df['date'] = pd.to_datetime(df['date'])
    df['Diff'] = (df['close'] > df['PrevDayClose']).astype(int)
    drop = [c for c in ['symbol','NextDayClose','NextDayTrend','PrevDayTrend','splits']
            if c in df.columns]
    df = df.drop(columns=drop)
    if 'dividends' not in df.columns:
        df.insert(df.columns.get_loc('adjclose') + 1, 'dividends', 0.0)
    df = df.dropna().drop(columns=['PrevDayClose'])
    return df.sort_values('date').reset_index(drop=True)


def get_trend_data(stock, trend,
                   down_split=None, down_end=None,
                   up_start=None,   up_split=None):
    ds = down_split or SPLIT_DATE
    us = up_start   or UPTREND_START
    up = up_split   or SPLIT_DATE
    if trend == 'downtrend':
        data_period = stock[stock['date'] >= ds].copy()
        if down_end:
            data_period = data_period[data_period['date'] <= down_end].copy()
        full_data = stock[stock['date'] <= down_end].copy() if down_end else stock.copy()
    else:
        data_period = stock[(stock['date'] >= us) & (stock['date'] < up)].copy()
        full_data   = stock[stock['date'] < up].copy()
    return data_period, full_data


def run_walkforward(model, data_tail, feat_cols, es):
    n    = len(data_tail)
    feat = data_tail[feat_cols].to_numpy().astype(np.float32)
    lbl  = data_tail['Diff'].to_numpy().astype(np.float32)
    preds = []

    for i in range(n - N_WARMUP):
        train_f = feat[:N_WARMUP - 1 + i]
        train_l = lbl [:N_WARMUP - 1 + i]
        test_f  = feat[N_WARMUP - 1 + i: N_WARMUP + 1 + i]
        test_l  = lbl [N_WARMUP - 1 + i: N_WARMUP + 1 + i]
        ts = N_WARMUP - 2 + i

        trg = tf.keras.preprocessing.sequence.TimeseriesGenerator(
            train_f, train_l, length=ts, batch_size=1)
        teg = tf.keras.preprocessing.sequence.TimeseriesGenerator(
            test_f, test_l, length=1, batch_size=1)

        model.fit(trg, epochs=FOLD_EPOCHS, callbacks=[es], verbose=0)
        p = model.predict(teg, verbose=0)
        preds.append(float(p[0][0]) if p.ndim > 1 else float(p[0]))
        print(f'  Folds remaining: {n - N_WARMUP - i}', flush=True)

    return np.array(preds)


# ── Classical walk-forward baselines (price-only; legacy baseline_text tag) ──

def run_lstm(data_tail: pd.DataFrame, feat_cols: list) -> np.ndarray:
    model = Sequential([
        LSTM(64, return_sequences=False, input_shape=(None, len(feat_cols))),
        Dropout(0.2),
        Dense(1, activation='sigmoid'),
    ])
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    es     = EarlyStopping(monitor='loss', patience=3, verbose=0)
    feat   = data_tail[feat_cols].to_numpy().astype(np.float32)
    labels = data_tail['Diff'].values.astype(np.float32)
    preds  = []
    for i in range(len(data_tail) - N_WARMUP):
        ts      = N_WARMUP - 2 + i
        train_f = feat[:N_WARMUP - 1 + i]
        train_l = labels[:N_WARMUP - 1 + i]
        test_f  = feat[N_WARMUP - 1 + i: N_WARMUP + 1 + i]
        test_l  = labels[N_WARMUP - 1 + i: N_WARMUP + 1 + i]
        trg = tf.keras.preprocessing.sequence.TimeseriesGenerator(
            train_f, train_l, length=ts, batch_size=1)
        teg = tf.keras.preprocessing.sequence.TimeseriesGenerator(
            test_f, test_l, length=1, batch_size=1)
        model.fit(trg, epochs=1, callbacks=[es], verbose=0)
        p = model.predict(teg, verbose=0)
        preds.append(float(p[0][0]))
        remaining = len(data_tail) - N_WARMUP - i
        if remaining % 10 == 0:
            print(f'  LSTM folds remaining: {remaining}', flush=True)
    return np.array(preds)


def run_arima(data_tail: pd.DataFrame) -> np.ndarray:
    close = data_tail['close'].values
    preds = []
    for i in range(len(data_tail) - N_WARMUP):
        train_close = close[:N_WARMUP - 1 + i + 1]
        try:
            mdl  = ARIMA(train_close, order=(1, 1, 1)).fit()
            fc   = mdl.forecast(steps=1)[0]
            pred = 1 if fc > train_close[-1] else 0
        except Exception:
            pred = 0
        preds.append(pred)
        remaining = len(data_tail) - N_WARMUP - i
        if remaining % 10 == 0:
            print(f'  ARIMA folds remaining: {remaining}', flush=True)
    return np.array(preds)


GBT_TRAIN_WINDOW = int(_env('BASELINE_GBT_WINDOW', '750'))


def gbt_features(stock: pd.DataFrame) -> pd.DataFrame:
    """Stationary features known at the close of each day (no label column).
    Raw price levels are avoided: trees cannot extrapolate past the training
    range, which the test-period prices routinely leave."""
    c = stock['close']
    f = pd.DataFrame(index=stock.index)
    for k in (1, 2, 5, 10, 20):
        f[f'ret{k}'] = c.pct_change(k)
    f['hl']      = (stock['high'] - stock['low']) / c
    f['oc']      = (c - stock['open']) / stock['open']
    f['vol_chg'] = stock['volume'].pct_change()
    f['vol20']   = c.pct_change().rolling(20).std()
    f['rsi']     = stock['rsi']
    f['slowk']   = stock['Slow k']
    f['slowd']   = stock['Slow d']
    f['macd_n']  = stock['MACD'] / c
    f['ema_gap'] = (stock['12-Day EMA'] - stock['26-Day EMA']) / c
    f['sar_gap'] = (c - stock['SAR']) / c
    f['bb_pos']  = ((c - stock['Lower Band'])
                    / (stock['Upper Band'] - stock['Lower Band']))
    f['dir0']    = (c > c.shift(1)).astype(float)
    return f.replace([np.inf, -np.inf], np.nan)


def run_gbt(stock: pd.DataFrame, target_dates) -> tuple:
    """Leak-free walk-forward GBT. For each target day d the signal day is the
    previous trading day t; the model sees features of day t' and the label
    'close[t'+1] > close[t']' only for pairs with t'+1 <= t, i.e. labels that
    are known at the close of t. No scaler: trees are invariant to monotone
    per-feature scaling. Returns (preds, up_probabilities)."""
    stock  = stock.sort_values('date').reset_index(drop=True)
    X      = gbt_features(stock)
    nxt    = stock['close'].shift(-1)
    y_next = (nxt > stock['close']).astype(float).where(nxt.notna())
    pos    = {d: i for i, d in enumerate(pd.to_datetime(stock['date']))}
    preds, probs = [], []
    for k, d in enumerate(pd.to_datetime(target_dates)):
        t   = pos[d] - 1
        idx = np.arange(max(0, t - GBT_TRAIN_WINDOW), t)
        Xt, yt = X.iloc[idx], y_next.iloc[idx]
        ok  = Xt.notna().all(axis=1) & yt.notna()
        clf = GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=0)
        clf.fit(Xt[ok], yt[ok].astype(int))
        p = clf.predict_proba(X.iloc[[t]].fillna(0))[0][list(clf.classes_).index(1)]
        probs.append(float(p))
        preds.append(int(p > 0.5))
        remaining = len(target_dates) - k - 1
        if remaining % 10 == 0:
            print(f'  GBT folds remaining: {remaining}', flush=True)
    return np.array(preds), np.array(probs)


def save_classical(triker, trend, name, y_pred, true_y, signal_dates, target_dates,
                   y_prob=None):
    n   = len(y_pred)
    acc = round((y_pred == true_y[:n]).mean() * 100, 2)
    df  = pd.DataFrame({
        '':             range(n),
        'y_PRED':       y_pred,
        'ground_truth': true_y[:n],
        'signal_date':  signal_dates[:n],
        'target_date':  target_dates[:n],
        'dates':        target_dates[:n],
    })
    if y_prob is not None:
        df['y_PROB'] = y_prob[:n]
    out_path = OUT_DIR_CLASSICAL / f'new_prediction_{triker}_{trend}_baseline_text_{name}_{acc}.csv'
    df.to_csv(out_path, index=False)
    print(f'Accuracy: {acc}%\nSaved → {out_path}', flush=True)


# ── Polarity (news-dependent; from baseline_news.py) ─────────────────────────

def load_textpolarity(ticker: str) -> pd.DataFrame:
    """textPolarity.csv is regenerated from finbert_scored_headlines by
    generate_textpolarity.py — one canonical file, no _scored variant."""
    path = NEWS_ROOT / ticker / 'textPolarity.csv'
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, format='%m/%d/%Y')
    return df


def run_polarity(data_tail: pd.DataFrame, textpol: pd.DataFrame,
                 threshold: float = 0.4) -> tuple:
    """Returns (preds, true_labels, signal_dates, target_dates)."""
    result_preds, result_true, result_signal, result_target = [], [], [], []
    labels = data_tail['Diff'].values
    dates  = pd.to_datetime(data_tail['date'].values)

    for i in range(len(data_tail) - N_WARMUP):
        signal_idx = N_WARMUP - 1 + i
        target_idx = N_WARMUP + i
        if target_idx >= len(data_tail):
            break
        signal_date = dates[signal_idx]
        if signal_date not in textpol.index:
            continue
        pol = textpol.loc[signal_date, 'Polarity']
        result_preds.append(1 if pol > threshold else 0)
        result_true.append(int(labels[target_idx]))
        result_signal.append(signal_date)
        result_target.append(dates[target_idx])

    return (np.array(result_preds), np.array(result_true),
            np.array(result_signal), np.array(result_target))


# ── Ensemble (majority vote over the six NN prediction CSVs; from the old
#    baseline_all.py vote stage, adapted to per-model CSV outputs) ────────────

def run_ensemble(triker: str, trend: str):
    """Majority vote (>= 3 of 6) over the latest NN prediction CSV per model.
    Pure post-processing: no training, no news. Rows aligned on signal_date."""
    frames = []
    for name in NN_MODELS:
        cands = sorted(OUT_DIR.glob(
            f'new_prediction_{triker}_{trend}_baseline_new_{name}_*.csv'),
            key=lambda p: p.stat().st_mtime)
        if not cands:
            print(f'[ensemble] SKIP: no prediction CSV for {name} '
                  f'({triker} {trend}) — run the NN models first')
            return
        df = pd.read_csv(cands[-1])
        frames.append(df.set_index('signal_date')[['y_PRED']]
                        .rename(columns={'y_PRED': name}))
    merged = frames[0]
    for f in frames[1:]:
        merged = merged.join(f, how='inner')
    ref = pd.read_csv(sorted(OUT_DIR.glob(
        f'new_prediction_{triker}_{trend}_baseline_new_{NN_MODELS[0]}_*.csv'),
        key=lambda p: p.stat().st_mtime)[-1]).set_index('signal_date')

    votes  = merged[list(NN_MODELS)].sum(axis=1)
    y_pred = (votes >= len(NN_MODELS) / 2).astype(int)
    ref    = ref.loc[merged.index]
    acc    = round((y_pred.values == ref['ground_truth'].values).mean() * 100, 2)

    out = pd.DataFrame({
        '':             range(len(merged)),
        'y_PRED':       y_pred.values,
        'ground_truth': ref['ground_truth'].values,
        'signal_date':  merged.index,
        'target_date':  ref['target_date'].values,
        'dates':        ref['dates'].values,
    })
    out_path = OUT_DIR / f'new_prediction_{triker}_{trend}_baseline_new_ensemble_{acc}.csv'
    out.to_csv(out_path, index=False)
    print(f'[ensemble] vote over {len(NN_MODELS)} models, {len(out)} rows, '
          f'acc={acc}% → {out_path}', flush=True)


# ── External heavy baselines (kept as their own files; called as subprocess) ─

def run_subprocess_stage(script: str, ticker: str, trend: str, extra_note: str):
    path = BASE_DIR / script
    if not path.exists():
        print(f'[{script}] SKIP: {path} not found')
        return
    print(f'[{script}] {extra_note}')
    cmd = [sys.executable, str(path), ticker, trend]
    print(f'[{script}] running: {" ".join(cmd)}', flush=True)
    rc = subprocess.call(cmd, cwd=BASE_DIR)
    print(f'[{script}] exit code {rc}', flush=True)


def main():
    pa = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument('--ticker',     required=True)
    pa.add_argument('--trend',      required=True, choices=['downtrend','uptrend'])
    pa.add_argument('--down-split', default=_env('DOWNTREND_SPLIT', SPLIT_DATE), dest='down_split')
    pa.add_argument('--down-end',   default=_env('DOWNTREND_END', '') or None,   dest='down_end')
    pa.add_argument('--up-start',   default=UPTREND_START, dest='up_start')
    pa.add_argument('--up-split',   default=SPLIT_DATE,    dest='up_split')
    pa.add_argument('--models',     nargs='+', dest='models', choices=list(ALL_MODELS),
                    default=(_env('BASELINE_MODELS', '').split() or list(ALL_MODELS[:11])),
                    help='models to run (default: BASELINE_MODELS from experiment.env)')
    args = pa.parse_args()
    ticker = args.ticker.upper()
    triker = ticker.lower()
    trend  = args.trend
    selected = args.models

    # ── stages that need the shared price pipeline ────────────────────────────
    pipeline_models = [m for m in selected
                       if m in NN_MODELS + CLASSICAL_MODELS + ('polarity',)]
    if pipeline_models:
        stock = load_stock(ticker)
        data_period, full_data = get_trend_data(
            stock, trend,
            down_split=args.down_split, down_end=args.down_end,
            up_start=args.up_start,    up_split=args.up_split,
        )
        data_tail = full_data.tail(len(data_period) + N_WARMUP).reset_index(drop=True)

        # Fit the scaler on history before the first target day only, so the
        # evaluation period's min/max never reaches the inputs.
        scaler = MinMaxScaler()
        feat_cols_all = list(stock.columns[2:19])
        first_target = data_tail['date'].iloc[N_WARMUP]
        history = full_data[full_data['date'] < first_target]
        scaler.fit(history[feat_cols_all])
        data_tail = data_tail.copy()
        data_tail[feat_cols_all] = scaler.transform(data_tail[feat_cols_all])

        feat_cols  = list(data_tail.columns[3:])
        n_features = len(feat_cols)
        print(f'[baseline] {ticker} {trend}  tail={len(data_tail)}  '
              f'features={n_features}  models={selected}', flush=True)

        true_y       = data_tail.iloc[N_WARMUP:]['Diff'].values
        target_dates = data_tail.iloc[N_WARMUP:]['date'].values
        signal_dates = data_tail.iloc[N_WARMUP-1:-1]['date'].values

        # classical (original feature set: columns[2:19])
        if 'lstm' in selected:
            print('\n=== Model: lstm ===', flush=True)
            preds = run_lstm(data_tail, feat_cols_all)
            save_classical(triker, trend, 'lstm', (preds > 0.5).astype(int),
                           true_y, signal_dates, target_dates)
        if 'arima' in selected:
            print('\n=== Model: arima ===', flush=True)
            raw_tail = full_data.tail(len(data_period) + N_WARMUP).reset_index(drop=True)
            save_classical(triker, trend, 'arima', run_arima(raw_tail),
                           true_y, signal_dates, target_dates)
        if 'gbt' in selected:
            print('\n=== Model: gbt ===', flush=True)
            gbt_preds, gbt_probs = run_gbt(stock, target_dates)
            save_classical(triker, trend, 'gbt', gbt_preds,
                           true_y, signal_dates, target_dates, y_prob=gbt_probs)

        # polarity (news)
        if 'polarity' in selected:
            print('\n=== Model: polarity (news) ===', flush=True)
            textpol = load_textpolarity(ticker)
            if textpol.empty:
                print(f'  SKIP: no textPolarity.csv for {ticker} '
                      f'(generate with generate_textpolarity.py)', flush=True)
            else:
                preds, true, sigs, tgts = run_polarity(data_tail, textpol)
                if len(preds):
                    save_classical(triker, trend, 'polarity', preds,
                                   true, sigs, tgts)
                else:
                    print('  SKIP: no matching dates.', flush=True)

        # NN models
        nn_selected = [(n, m) for n, m in build_models(n_features) if n in selected]
        es = EarlyStopping(monitor='loss', patience=3, verbose=0)
        for name, model in nn_selected:
            print(f'\n=== Model: {name} ===', flush=True)
            raw_preds = run_walkforward(model, data_tail, feat_cols, es)
            y_pred = (raw_preds > 0.5).astype(int)
            cr  = classification_report(true_y[:len(y_pred)], y_pred, output_dict=True)
            acc = round(cr['accuracy'] * 100, 2)
            print(f'Accuracy: {acc}%', flush=True)
            n = len(y_pred)
            df_out = pd.DataFrame({
                '':             range(n),
                'y_PRED':       y_pred,
                'ground_truth': true_y[:n],
                'signal_date':  signal_dates[:n],
                'target_date':  target_dates[:n],
                'dates':        target_dates[:n],
            })
            out_path = OUT_DIR / f'new_prediction_{triker}_{trend}_baseline_new_{name}_{acc}.csv'
            df_out.to_csv(out_path, index=False)
            print(f'Saved → {out_path}', flush=True)

    # ── post-processing / external stages ─────────────────────────────────────
    if 'ensemble' in selected:
        print('\n=== Model: ensemble (majority vote) ===', flush=True)
        run_ensemble(triker, trend)

    if 'gcn' in selected:
        print('\n=== Model: gcn (GCN-LSTM without BERT) ===', flush=True)
        run_subprocess_stage(
            'gcn_lstm_withoutbert.py', ticker, trend,
            'note: word graph is built from news titles; without '
            'Single_newsheadline_day CSVs it falls back to empty titles')

    if '2dcnn' in selected:
        print('\n=== Model: 2dcnn (multi-stock 2D-CNN) ===', flush=True)
        run_subprocess_stage(
            'multi_stock_d2-3-2_newtickers.py', triker, trend,
            'note: uses textPolarity.csv when present, neutral stub otherwise')


if __name__ == '__main__':
    main()
