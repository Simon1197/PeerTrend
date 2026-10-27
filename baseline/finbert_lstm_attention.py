import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['KERAS_BACKEND'] = 'tensorflow'
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_HOME', os.path.join(os.path.dirname(os.path.abspath(__file__)), '.hf-cache'))

import gc
import math
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf
from transformers import AutoTokenizer, TFAutoModel
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
import scipy.special
from keras.models import Model
from keras.layers import Dense, LSTM
import keras_tuner

physical_devices = tf.config.experimental.list_physical_devices('GPU')
for device in physical_devices:
    tf.config.experimental.set_memory_growth(device, True)

_strategy = tf.distribute.MirroredStrategy()

# ── Constants ─────────────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).resolve().parent
OUTPUT_ROOT     = BASE_DIR / 'outputs'
OUTPUT_INFO_DIR = OUTPUT_ROOT / 'stock_info' / 'finbert'
FINBERT_MODEL_NAME = 'ProsusAI/finbert'
MAX_LENGTH  = 54
N_FEATURES  = 17

os.environ.setdefault('HF_HOME', str(BASE_DIR / '.hf-cache'))

# ── CLI ───────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--ticker',      default='AAPL')
    p.add_argument('--trend',       default='downtrend', choices=['downtrend', 'uptrend'])
    p.add_argument('--pooling',     default='attention', choices=['mean', 'attention'])
    p.add_argument('--max-titles',  type=int, default=50, dest='max_titles')
    p.add_argument('--news-root',   default=None, dest='news_root')
    p.add_argument('--stocks-root', default=None, dest='stocks_root')
    p.add_argument('--max-trials',  type=int, default=10, dest='max_trials')
    p.add_argument('--tune-epochs', type=int, default=3,  dest='tune_epochs')
    p.add_argument('--fold-epochs', type=int, default=1, dest='fold_epochs')
    p.add_argument('--start-date',  default=None, dest='start_date',
                   help='Evaluation period start date YYYY-MM-DD (uptrend first half start)')
    p.add_argument('--end-date',    default=None, dest='end_date',
                   help='Evaluation period end date YYYY-MM-DD')
    p.add_argument('--split-date',  default=None, dest='split_date',
                   help='Date that divides uptrend/downtrend; auto-computed as row midpoint if omitted')
    p.add_argument('--warmup-end-date', default=None, dest='warmup_end_date',
                   help='Warm-up data cutoff date (must be < eval start); '
                        'defaults to eval start minus 1 day')
    p.add_argument('--warmup-epochs',   type=int, default=5,  dest='warmup_epochs')
    p.add_argument('--warmup-seq-len',  type=int, default=60, dest='warmup_seq_len')
    p.add_argument('--warmup-target',   default='return',
                   choices=['return', 'direction', 'multitask'], dest='warmup_target')
    p.add_argument('--skip-warmup',     action='store_true',  dest='skip_warmup')
    p.add_argument('--skip-tuner',      action='store_true',  dest='skip_tuner',
                   help='Skip Keras Tuner search; use default hyperparameters for walk-forward')
    p.add_argument('--no-class-weight',          action='store_true', dest='no_class_weight')
    p.add_argument('--no-retain-fold-weights',   action='store_true', dest='no_retain_fold_weights')
    p.add_argument('--fold-lr-scale',            type=float, default=0.1, dest='fold_lr_scale')
    p.add_argument('--no-warmup-class-weight',   action='store_true', dest='no_warmup_class_weight')
    p.add_argument('--no-temperature-calibration', action='store_true', dest='no_temperature_calibration')
    p.add_argument('--seed', type=int, default=None,
                   help='Seed random/numpy/tf for reproducibility; output filenames '
                        'gain a _seed{N} suffix so runs do not overwrite each other')
    return p.parse_args()

# ── Data loading ──────────────────────────────────────────────────────────────
def load_news_by_date(news_dir: Path) -> dict:
    """Return {date_str: [title, ...]} from headlines_YYYY-MM-DD.csv files."""
    result = {}
    for csv_path in sorted(news_dir.glob('headlines_????-??-??.csv')):
        date_str = csv_path.stem.replace('headlines_', '')
        try:
            df = pd.read_csv(csv_path)
        except Exception:
            continue
        if 'Titles' not in df.columns or df.empty:
            continue
        titles = [t for t in df['Titles'].fillna('').astype(str).tolist() if str(t).strip()]
        if titles:
            result[date_str] = titles
    return result


def load_stock_df(stocks_dir: Path, ticker: str) -> pd.DataFrame:
    """Load stock CSV for ticker, compute Diff/TargetDiff/NextDate, drop unused columns.

    TargetDiff and NextDate are computed on the full trading calendar BEFORE the
    news join, so the label is always the next trading day's Diff even when the
    next calendar day has no news.
    """
    ticker_dir = stocks_dir / ticker
    candidates = sorted(ticker_dir.glob(f'stocks_ts_{ticker}_*.csv'))
    if not candidates:
        raise FileNotFoundError(f'No stock CSV for {ticker} in {ticker_dir}')

    def _start_date(p):
        parts = p.stem.split('_')
        try:
            return pd.Timestamp(parts[-2])
        except Exception:
            return pd.Timestamp.max

    csv_path = min(candidates, key=_start_date)
    df = pd.read_csv(csv_path, encoding='utf-8-sig')
    df['date'] = pd.to_datetime(df['date'])
    df['Diff'] = (df['close'] > df['PrevDayClose']).astype(int)
    if 'dividends' not in df.columns:
        df.insert(df.columns.get_loc('adjclose') + 1, 'dividends', 0.0)
    drop_cols = [c for c in ['symbol', 'NextDayClose', 'NextDayTrend', 'PrevDayTrend', 'splits']
                 if c in df.columns]
    df = df.drop(columns=drop_cols)
    df = df.sort_values('date').reset_index(drop=True)
    # Label on the full trading calendar: next trading day's Diff (and its date)
    df['TargetDiff'] = df['Diff'].shift(-1)
    df['NextDate']   = df['date'].shift(-1)
    return df


def build_aligned_dataset(news_dict: dict, stock_df: pd.DataFrame) -> pd.DataFrame:
    """Align news titles onto the full stock trading calendar.

    Every trading day is kept; days without news get titles=[] (tokenize_day
    emits an all-zero title_mask for them, which both pooling layers handle).
    TargetDiff/NextDate come from the stock calendar (load_stock_df); no
    re-derivation after alignment, so news gaps cannot shift the label target.
    """
    news_series = pd.Series({pd.Timestamp(d): t for d, t in news_dict.items()})
    merged = stock_df.copy()
    merged['titles'] = merged['date'].map(news_series)
    merged['titles'] = merged['titles'].apply(lambda x: x if isinstance(x, list) else [])
    merged = merged.dropna()   # titles already filled; [] is not NaN
    merged = merged.drop(columns=['PrevDayClose'], errors='ignore')
    merged = merged.dropna(subset=['TargetDiff'])
    merged['date']     = merged['date'].dt.strftime('%Y-%m-%d')
    merged['NextDate'] = merged['NextDate'].dt.strftime('%Y-%m-%d')
    return merged.reset_index(drop=True)

# ── Feature columns (explicit exclusion; fails loudly on layout changes) ─────
FEATURE_COLS = None
NON_FEATURE_COLS = ('date', 'titles', 'open', 'PrevDayClose', 'TargetDiff', 'NextDate')


def set_feature_cols(aligned_df: pd.DataFrame):
    global FEATURE_COLS
    FEATURE_COLS = [c for c in aligned_df.columns if c not in NON_FEATURE_COLS]
    assert len(FEATURE_COLS) == N_FEATURES, (
        f'FEATURE_COLS has {len(FEATURE_COLS)} columns, expected {N_FEATURES}: {FEATURE_COLS}'
    )
    assert 'TargetDiff' not in FEATURE_COLS and 'NextDate' not in FEATURE_COLS

# ── Tokenization ──────────────────────────────────────────────────────────────
def tokenize_day(titles: list, tokenizer, max_titles: int, max_length: int):
    """
    Pad/truncate titles to max_titles, tokenize.
    Returns (input_ids, attention_mask, token_type_ids, title_mask) as numpy arrays.
    Shapes: (max_titles, max_length) and (max_titles,).
    """
    padded = (list(titles)[:max_titles] + [''] * max_titles)[:max_titles]
    mask = np.array([1.0 if str(t).strip() else 0.0 for t in padded], dtype=np.float32)

    enc = tokenizer(
        padded,
        padding='max_length',
        truncation=True,
        max_length=max_length,
        return_tensors='np',
    )
    # Zero out token tensors for padding positions
    real_count = int(mask.sum())
    if real_count < max_titles:
        enc['input_ids'][real_count:]      = 0
        enc['attention_mask'][real_count:] = 0
        enc['token_type_ids'][real_count:] = 0

    return (
        enc['input_ids'].astype(np.int32),
        enc['attention_mask'].astype(np.int32),
        enc['token_type_ids'].astype(np.int32),
        mask,
    )


def make_multimodal_dataset(df, seq_len: int, max_titles: int, tokenizer, batch_size: int = 1):
    feature_data = df[FEATURE_COLS].to_numpy().astype(np.float32)
    labels       = df['TargetDiff'].to_numpy().astype(np.float32)

    n_samples = len(df) - seq_len + 1
    if n_samples <= 0:
        raise ValueError(f'make_multimodal_dataset: need len(df)>={seq_len}, got {len(df)}')

    price_windows = np.stack([feature_data[i:i + seq_len] for i in range(n_samples)])

    today_start = seq_len - 1
    labels      = labels[today_start:]
    today_rows  = df.iloc[today_start:].reset_index(drop=True)

    all_ids, all_am, all_tts, all_tm = [], [], [], []
    for _, row in today_rows.iterrows():
        ids, am, tts, tm = tokenize_day(row['titles'], tokenizer, max_titles, MAX_LENGTH)
        all_ids.append(ids)
        all_am.append(am)
        all_tts.append(tts)
        all_tm.append(tm)

    all_ids = np.array(all_ids, dtype=np.int32)
    all_am  = np.array(all_am,  dtype=np.int32)
    all_tts = np.array(all_tts, dtype=np.int32)
    all_tm  = np.array(all_tm,  dtype=np.float32)

    return (
        tf.data.Dataset.from_tensor_slices(
            ((price_windows, all_ids, all_am, all_tts, all_tm), labels)
        )
        .batch(batch_size, drop_remainder=True)
    )


def make_multimodal_dataset_from_arrays(
    feature_data: np.ndarray, labels: np.ndarray,
    pre_ids: np.ndarray, pre_am: np.ndarray,
    pre_tts: np.ndarray, pre_tm: np.ndarray,
    seq_len: int, batch_size: int = 1,
):
    """Walk-forward variant: uses pre-tokenized arrays to avoid per-fold CPU overhead."""
    n_samples = len(feature_data) - seq_len + 1
    if n_samples <= 0:
        raise ValueError(f'make_multimodal_dataset_from_arrays: need len>={seq_len}, got {len(feature_data)}')
    price_windows = np.stack([feature_data[i:i + seq_len] for i in range(n_samples)])
    s = seq_len - 1
    return (
        tf.data.Dataset.from_tensor_slices((
            (price_windows,
             pre_ids[s:s + n_samples], pre_am[s:s + n_samples],
             pre_tts[s:s + n_samples], pre_tm[s:s + n_samples]),
            labels[s:s + n_samples],
        ))
        .batch(batch_size, drop_remainder=True)
    )


def make_expanding_dataset(feat, lbl, ids, am, tts, tm, j_end, scaler,
                            j_start=0, min_seq=5, n_gpus=1):
    """
    Yields expanding sequences tiled to batch_size=n_gpus for MirroredStrategy.
    Each sample: input = scaler.transform(feat[0:j+1]) at its true length j+1
    (no padding), label = lbl[j] (next-day target).
    Tiling gives each GPU exactly 1 replica — equivalent to single-GPU batch_size=1.

    Sequences are variable-length (time dimension None in the output signature),
    the same unpadded form used at inference, so no Masking layer is needed.
    The LSTM layers run with use_cudnn=False (CuDNN rejects batch_size=1), which
    supports dynamic sequence lengths with a single graph trace.
    """
    start  = max(j_start, min_seq)
    n_feat = feat.shape[1]
    max_t  = ids.shape[1]
    max_l  = ids.shape[2]

    def _gen():
        for j in range(start, j_end):
            window = scaler.transform(feat[0:j + 1]).astype(np.float32)
            yield (
                (np.tile(window.reshape(1, j + 1, n_feat), [n_gpus, 1, 1]),
                 np.tile(ids[j:j + 1], [n_gpus, 1, 1]),
                 np.tile(am [j:j + 1], [n_gpus, 1, 1]),
                 np.tile(tts[j:j + 1], [n_gpus, 1, 1]),
                 np.tile(tm [j:j + 1], [n_gpus, 1])),
                np.tile(lbl[j:j + 1].astype(np.float32), [n_gpus]),
            )

    return tf.data.Dataset.from_generator(
        _gen,
        output_signature=(
            (tf.TensorSpec(shape=(n_gpus, None, n_feat), dtype=tf.float32),
             tf.TensorSpec(shape=(n_gpus, max_t, max_l), dtype=tf.int32),
             tf.TensorSpec(shape=(n_gpus, max_t, max_l), dtype=tf.int32),
             tf.TensorSpec(shape=(n_gpus, max_t, max_l), dtype=tf.int32),
             tf.TensorSpec(shape=(n_gpus, max_t),         dtype=tf.float32)),
            tf.TensorSpec(shape=(n_gpus,),                dtype=tf.float32),
        ),
    )

# ── Keras layers ──────────────────────────────────────────────────────────────
class MultiTitleFinBERTLayer(tf.keras.layers.Layer):
    def __init__(self, model_name: str, **kwargs):
        super().__init__(**kwargs)
        self.model_name = model_name
        self.encoder = TFAutoModel.from_pretrained(model_name, local_files_only=True)

    def call(self, inputs, training=False):
        ids = inputs['input_ids']        # (B, T, L)
        am  = inputs['attention_mask']   # (B, T, L)
        tts = inputs['token_type_ids']   # (B, T, L)

        shape = tf.shape(ids)
        B, T, L = shape[0], shape[1], shape[2]

        ids_2d = tf.reshape(ids, (B * T, L))
        am_2d  = tf.reshape(am,  (B * T, L))
        tts_2d = tf.reshape(tts, (B * T, L))

        out    = self.encoder(input_ids=ids_2d, attention_mask=am_2d,
                              token_type_ids=tts_2d, training=training)
        pooled = out.pooler_output          # (B*T, 768)
        return tf.reshape(pooled, (B, T, 768))

    def get_config(self):
        cfg = super().get_config()
        cfg['model_name'] = self.model_name
        return cfg


class MeanPoolingLayer(tf.keras.layers.Layer):
    def call(self, inputs):
        embeddings, title_mask = inputs            # (B,T,768), (B,T)
        mask_exp = tf.expand_dims(title_mask, -1)  # (B,T,1)
        masked   = embeddings * mask_exp
        count    = tf.reduce_sum(title_mask, axis=1, keepdims=True)  # (B,1)
        count    = tf.maximum(count, 1.0)
        return tf.reduce_sum(masked, axis=1) / count  # (B,768)


class AttentionPoolingLayer(tf.keras.layers.Layer):
    def build(self, input_shape):
        self.q = self.add_weight(
            name='query', shape=(768,),
            initializer='glorot_uniform', trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        embeddings, title_mask = inputs            # (B,T,768), (B,T)
        scale        = math.sqrt(768)
        scores       = tf.einsum('bth,h->bt', embeddings, self.q) / scale  # (B,T)
        mask_penalty = (1.0 - title_mask) * -1e9
        scores       = scores + mask_penalty
        weights      = tf.nn.softmax(scores, axis=-1)                       # (B,T)
        return tf.einsum('bt,bth->bh', weights, embeddings)                 # (B,768)

# ── Price LSTM ────────────────────────────────────────────────────────────────
def build_price_lstm(n_features: int):
    # use_cudnn=False: CuDNN DoRnnBackward crashes when batch_size=1, which happens
    # in every walk-forward fold (make_expanding_dataset yields one sample at a time).
    # LayerNormalization: batch-size-independent (walk-forward trains at batch=1,
    # where BatchNormalization statistics collapse) and needs no adapt().
    m = tf.keras.Sequential([
        LSTM(500, return_sequences=True, input_shape=(None, n_features), use_cudnn=False),
        tf.keras.layers.LayerNormalization(),
        LSTM(450, dropout=0.1, use_cudnn=False),
        tf.keras.layers.LayerNormalization(),
        Dense(72),
    ])
    return Model(m.inputs, m.outputs)

# ── Module-level shared sub-models ────────────────────────────────────────────
_tokenizer       = None
_finbert_encoder = None
_lstm_model      = None
_pooling         = 'attention'
_max_titles      = 50


def _init_models(pooling: str, max_titles: int):
    global _tokenizer, _finbert_encoder, _lstm_model, _pooling, _max_titles
    _pooling    = pooling
    _max_titles = max_titles
    _tokenizer  = AutoTokenizer.from_pretrained(FINBERT_MODEL_NAME, local_files_only=True)
    with _strategy.scope():
        _finbert_encoder = MultiTitleFinBERTLayer(FINBERT_MODEL_NAME, name='finbert_encoder')
        _lstm_model = build_price_lstm(N_FEATURES)

# ── HyperModel ────────────────────────────────────────────────────────────────
class MyHyperModel(keras_tuner.HyperModel):
    def __init__(self, lstm_init_w, finbert_init_w):
        super().__init__()
        self._lstm_init_w    = lstm_init_w
        self._finbert_init_w = finbert_init_w

    def build(self, hp, classes=1):
        # Reset shared globals to warmup baseline so each trial is independent
        _lstm_model.set_weights(self._lstm_init_w)
        _finbert_encoder.encoder.set_weights(self._finbert_init_w)

        lstm_input   = tf.keras.layers.Input(shape=(None, N_FEATURES),         dtype=tf.float32, name='Price')
        input_ids    = tf.keras.layers.Input(shape=(_max_titles, MAX_LENGTH),   dtype=tf.int32,   name='input_word_ids')
        input_mask   = tf.keras.layers.Input(shape=(_max_titles, MAX_LENGTH),   dtype=tf.int32,   name='input_mask')
        segment_ids  = tf.keras.layers.Input(shape=(_max_titles, MAX_LENGTH),   dtype=tf.int32,   name='segment_ids')
        title_mask_i = tf.keras.layers.Input(shape=(_max_titles,),              dtype=tf.float32, name='title_mask')

        lstm_out = _lstm_model(lstm_input)
        if isinstance(lstm_out, list):
            lstm_out = lstm_out[0]

        embeddings = _finbert_encoder({
            'input_ids':      input_ids,
            'attention_mask': input_mask,
            'token_type_ids': segment_ids,
        })

        if _pooling == 'attention':
            daily_emb = AttentionPoolingLayer()([embeddings, title_mask_i])
        else:
            daily_emb = MeanPoolingLayer()([embeddings, title_mask_i])

        merged = tf.keras.layers.Concatenate()([lstm_out, daily_emb])

        for i in range(hp.Int('num_layer', min_value=2, max_value=8, step=2)):
            merged = tf.keras.layers.LayerNormalization()(merged)
            merged = tf.keras.layers.Dense(
                hp.Int(f'Dense_{i}', min_value=40, max_value=160, step=20),
                activation='relu',
            )(merged)

        output = tf.keras.layers.Dense(1, activation='sigmoid', name='class')(merged)
        model  = Model([lstm_input, input_ids, input_mask, segment_ids, title_mask_i], output)

        lr = hp.Float('lr', min_value=1e-5, max_value=3e-4, sampling='log')
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
            loss='binary_crossentropy',
            metrics=['accuracy'],
        )
        return model

    def fit(self, hp, model, x, *args, **kwargs):
        return model.fit(x, *args, shuffle=hp.Boolean('shuffle'), **kwargs)

# ── Trend helpers ─────────────────────────────────────────────────────────────
def get_trend_data(trend: str, aligned_df: pd.DataFrame,
                   start_date: str = None, end_date: str = None, split_date: str = None):
    """
    Returns (data_period, full_data).

    With custom dates (start_date / end_date / split_date):
      uptrend   → data_period = [start_date, split_date)
                  full_data   = aligned up to split_date
      downtrend → data_period = [split_date, end_date]
                  full_data   = all aligned data

    Without custom dates (legacy behaviour):
      uptrend   → 2021-07-01 to 2021-12-31
      downtrend → 2022-01-01 onwards
    """
    if start_date or end_date or split_date:
        if trend == 'uptrend':
            data_period = aligned_df[
                (aligned_df['date'] >= start_date) & (aligned_df['date'] < split_date)
            ].copy()
            full_data = aligned_df[aligned_df['date'] < split_date].copy()
        else:  # downtrend
            data_period = aligned_df[aligned_df['date'] >= split_date].copy()
            if end_date:
                data_period = data_period[data_period['date'] <= end_date].copy()
            # full_data must also be capped at end_date to keep data_tail aligned
            if end_date:
                full_data = aligned_df[aligned_df['date'] <= end_date].copy()
            else:
                full_data = aligned_df.copy()
    else:
        if trend == 'downtrend':
            data_period = aligned_df[aligned_df['date'] >= '2022-01-01'].copy()
            full_data   = aligned_df.copy()
        elif trend == 'uptrend':
            data_period = aligned_df[
                (aligned_df['date'] >= '2021-07-01') & (aligned_df['date'] < '2022-01-01')
            ].copy()
            full_data = aligned_df[aligned_df['date'] < '2022-01-01'].copy()
            if data_period.empty:
                raise ValueError(
                    "Default uptrend range 2021-07-01 to 2021-12-31 not found in aligned data. "
                    "Use --start-date and --split-date to specify the evaluation window."
                )
        else:
            raise ValueError(f'Unknown trend: {trend!r}')
    return data_period, full_data

# ── Warm-up helpers ──────────────────────────────────────────────────────────
def get_eval_start_date(args, data_period: pd.DataFrame) -> pd.Timestamp:
    if args.start_date and getattr(args, 'trend', None) == 'uptrend':
        return pd.Timestamp(args.start_date)
    if args.split_date:
        return pd.Timestamp(args.split_date)
    return pd.Timestamp(data_period['date'].min())


def build_warmup_dataset(stock_df: pd.DataFrame, warmup_end_date: str,
                         seq_len: int, warmup_target: str,
                         scaler, batch_size: int = 32,
                         class_weighting: bool = False):
    df = stock_df[stock_df['date'] <= pd.Timestamp(warmup_end_date)].copy()
    df = df.dropna(subset=FEATURE_COLS + ['close'])
    df['next_return']      = (df['close'].shift(-1) - df['close']) / df['close']
    df['target_direction'] = (df['close'].shift(-1) > df['close']).astype(int)
    df = df.dropna(subset=['next_return'])

    feature_data = df[FEATURE_COLS].to_numpy().astype(np.float32)
    feature_data = scaler.fit_transform(feature_data).astype(np.float32)

    n = len(df) - seq_len + 1
    if n <= 0:
        raise ValueError(f'build_warmup_dataset: need len(df)>={seq_len}, got {len(df)}')

    windows = np.stack([feature_data[i:i + seq_len] for i in range(n)])
    dir_arr = df['target_direction'].to_numpy().astype(np.float32)[seq_len - 1:].reshape(-1, 1)
    ret_arr = df['next_return'].to_numpy().astype(np.float32)[seq_len - 1:].reshape(-1, 1)

    if warmup_target == 'return':
        targets = ret_arr
    elif warmup_target == 'direction':
        targets = dir_arr
    else:  # multitask — dict matches named outputs in build_warmup_model
        targets = {'direction': dir_arr, 'return': ret_arr}

    tensors = (windows, targets)
    if warmup_target == 'multitask' and class_weighting:
        # Keras rejects class_weight for multi-output models; embed balanced
        # per-sample weights for the direction head instead.
        flat = dir_arr.flatten()
        n0, n1 = int((flat == 0).sum()), int((flat == 1).sum())
        if n0 > 0 and n1 > 0:
            n_tot = n0 + n1
            w = np.where(flat == 1, n_tot / (2 * n1), n_tot / (2 * n0)).astype(np.float32)
            tensors = (windows, targets,
                       {'direction': w, 'return': np.ones_like(w)})

    return (
        tf.data.Dataset.from_tensor_slices(tensors)
        .batch(batch_size, drop_remainder=True)
    )


def build_warmup_model(lstm_model, warmup_target: str):
    inp      = tf.keras.layers.Input(shape=(None, N_FEATURES), dtype=tf.float32, name='warmup_price')
    lstm_out = lstm_model(inp)
    if isinstance(lstm_out, list):
        lstm_out = lstm_out[0]

    if warmup_target == 'return':
        out   = tf.keras.layers.Dense(1, name='return_head')(lstm_out)
        model = tf.keras.Model(inp, out)
        model.compile(optimizer='adam', loss='huber')
    elif warmup_target == 'direction':
        out   = tf.keras.layers.Dense(1, activation='sigmoid', name='dir_head')(lstm_out)
        model = tf.keras.Model(inp, out)
        model.compile(optimizer='adam', loss='binary_crossentropy')
    else:  # multitask — dict outputs so Keras 3 maps dict y/sample_weight by name
        dir_out = tf.keras.layers.Dense(1, activation='sigmoid', name='direction')(lstm_out)
        ret_out = tf.keras.layers.Dense(1, name='return')(lstm_out)
        model   = tf.keras.Model(inp, {'direction': dir_out, 'return': ret_out})
        model.compile(
            optimizer='adam',
            loss={'direction': 'binary_crossentropy', 'return': 'huber'},
            loss_weights={'direction': 1.0, 'return': 0.2},
        )
    return model


def run_warmup(lstm_model, stock_df: pd.DataFrame, args) -> None:
    warmup_scaler = MinMaxScaler()
    warmup_ds = build_warmup_dataset(
        stock_df,
        warmup_end_date=args.warmup_end_date,
        seq_len=args.warmup_seq_len,
        warmup_target=args.warmup_target,
        scaler=warmup_scaler,
        class_weighting=(args.warmup_target == 'multitask'
                         and not args.no_warmup_class_weight),
    )
    with _strategy.scope():
        warmup_model = build_warmup_model(lstm_model, args.warmup_target)
    # Single-output direction uses class_weight; multitask weighting is embedded
    # in the dataset as per-sample weights (see build_warmup_dataset).
    wu_cw = None
    if args.warmup_target == 'direction' and not args.no_warmup_class_weight:
        df_wu = stock_df[stock_df['date'] <= pd.Timestamp(args.warmup_end_date)].copy()
        wu_labels = (df_wu['close'].shift(-1) > df_wu['close']).astype(int).dropna().values
        n0w, n1w = int((wu_labels == 0).sum()), int((wu_labels == 1).sum())
        if n0w > 0 and n1w > 0:
            n_wu = n0w + n1w
            wu_cw = {0: n_wu / (2 * n0w), 1: n_wu / (2 * n1w)}
    print(f'Warm-up: {args.warmup_target} target, {args.warmup_epochs} epochs')
    warmup_model.fit(warmup_ds, epochs=args.warmup_epochs, verbose=1, class_weight=wu_cw)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    if args.seed is not None:
        import random
        random.seed(args.seed)
        np.random.seed(args.seed)
        tf.random.set_seed(args.seed)
        print(f'Seeded random/numpy/tf with {args.seed}')
    seed_tag = f'_seed{args.seed}' if args.seed is not None else ''
    OUTPUT_INFO_DIR.mkdir(parents=True, exist_ok=True)

    ticker = args.ticker.upper()
    triker = ticker.lower()
    trend  = args.trend

    news_root   = Path(args.news_root)   if args.news_root   else BASE_DIR / 'data' / 'new' / 'news'
    stocks_root = Path(args.stocks_root) if args.stocks_root else BASE_DIR / 'data' / 'new' / 'stocks'

    # Load and align data
    news_dir  = news_root / ticker / 'finbert_scored_headlines'
    news_dict = load_news_by_date(news_dir)
    stock_df  = load_stock_df(stocks_root, ticker)
    aligned   = build_aligned_dataset(news_dict, stock_df)
    set_feature_cols(aligned)
    aligned[FEATURE_COLS] = aligned[FEATURE_COLS].astype(np.float32)

    print(aligned)
    print(f'Aligned rows: {len(aligned)}, FEATURE_COLS: {FEATURE_COLS}')

    # ── Compute evaluation window (needed for leakage guard and walk-forward) ──
    split_date = args.split_date
    if split_date is None and args.start_date:
        end_cap     = args.end_date or aligned['date'].max()
        eval_window = aligned[
            (aligned['date'] >= args.start_date) & (aligned['date'] <= end_cap)
        ]
        if len(eval_window) > 0:
            split_date = eval_window.iloc[len(eval_window) // 2]['date']
            print(f'Auto split_date: {split_date}')

    data_period, full_data = get_trend_data(
        trend, aligned,
        start_date=args.start_date,
        end_date=args.end_date,
        split_date=split_date,
    )
    print(data_period)

    # ── Leakage guard (before _init_models / run_warmup) ─────────────────────
    if not args.skip_warmup:
        eval_start = get_eval_start_date(args, data_period)
        if args.warmup_end_date is None:
            args.warmup_end_date = (eval_start - pd.Timedelta(days=1)).strftime('%Y-%m-%d')
            print(f'Auto warmup_end_date: {args.warmup_end_date} (eval start - 1 day)')
        elif pd.Timestamp(args.warmup_end_date) >= eval_start:
            raise ValueError(
                f'--warmup-end-date {args.warmup_end_date!r} must be '
                f'< eval start {eval_start.date()}'
            )

    # ── Init shared models ────────────────────────────────────────────────────
    _init_models(args.pooling, args.max_titles)
    n_gpus = _strategy.num_replicas_in_sync
    print(f'Using {n_gpus} GPU(s) via MirroredStrategy')

    # ── Warm-up phase ─────────────────────────────────────────────────────────
    if not args.skip_warmup:
        run_warmup(_lstm_model, stock_df, args)

    # Baseline weights: post-warmup (or random if --skip-warmup)
    _lstm_init_w    = _lstm_model.get_weights()
    _finbert_init_w = _finbert_encoder.encoder.get_weights()

    earlystopping = tf.keras.callbacks.EarlyStopping(
        monitor='val_accuracy', mode='max', patience=10,
        restore_best_weights=True, verbose=1,
    )

    # ── Keras Tuner phase ─────────────────────────────────────────────────────
    # Restrict to pre-evaluation data only to prevent leakage into walk-forward period
    eval_cutoff = get_eval_start_date(args, data_period).strftime('%Y-%m-%d')
    tune_pool   = aligned[aligned['date'] < eval_cutoff].copy()
    if len(tune_pool) < 20:
        print(f'WARNING: only {len(tune_pool)} pre-evaluation rows available for tuner '
              f'(cutoff={eval_cutoff}); falling back to all aligned data.')
        tune_pool = aligned.copy()
    else:
        print(f'Tuner pool: {len(tune_pool)} rows (< {eval_cutoff}), no leakage.')
    m = len(tune_pool)
    train_tune = tune_pool.iloc[:m // 2].copy()
    test_tune  = tune_pool.iloc[m // 2:].copy()

    tune_scaler = MinMaxScaler()
    tune_scaler.fit(train_tune[FEATURE_COLS])
    train_tune[FEATURE_COLS] = tune_scaler.transform(train_tune[FEATURE_COLS])
    test_tune[FEATURE_COLS]  = tune_scaler.transform(test_tune[FEATURE_COLS])

    train_data = make_multimodal_dataset(train_tune, 10, args.max_titles, _tokenizer, batch_size=n_gpus)
    test_data  = make_multimodal_dataset(test_tune,  10, args.max_titles, _tokenizer, batch_size=n_gpus)
    print(train_data.element_spec)

    if args.skip_tuner:
        print('Tuner skipped — using default hyperparameters.')
        best_hps = [keras_tuner.HyperParameters()]
    else:
        tuner = keras_tuner.BayesianOptimization(
            hypermodel=MyHyperModel(_lstm_init_w, _finbert_init_w),
            objective='val_accuracy',
            max_trials=args.max_trials,
            overwrite=True,
            directory='BO_search_dir',
            project_name='multimodal_attention_finbert',
            distribution_strategy=_strategy,
        )
        tuner.search(
            x=train_data,
            validation_data=test_data,
            epochs=args.tune_epochs,
            callbacks=[earlystopping],
        )
        tuner.results_summary(1)

        # Restore to pre-tuner state
        _lstm_model.set_weights(_lstm_init_w)
        _finbert_encoder.encoder.set_weights(_finbert_init_w)

        best_hps = tuner.get_best_hyperparameters(1)

    # ── Walk-forward phase ────────────────────────────────────────────────────
    data_tail = full_data.tail(len(data_period) + 20).copy()
    print(f'data_tail rows: {len(data_tail)}', flush=True)

    # Pre-tokenize once — eliminates per-fold CPU tokenization bottleneck
    print('Pre-tokenizing data_tail titles...', flush=True)
    _tail_ids, _tail_am, _tail_tts, _tail_tm = [], [], [], []
    for _, row in data_tail.iterrows():
        ids, am, tts, tm = tokenize_day(row['titles'], _tokenizer, args.max_titles, MAX_LENGTH)
        _tail_ids.append(ids); _tail_am.append(am)
        _tail_tts.append(tts); _tail_tm.append(tm)
    _tail_ids  = np.array(_tail_ids,  dtype=np.int32)
    _tail_am   = np.array(_tail_am,   dtype=np.int32)
    _tail_tts  = np.array(_tail_tts,  dtype=np.int32)
    _tail_tm   = np.array(_tail_tm,   dtype=np.float32)
    _tail_feat = data_tail[FEATURE_COLS].to_numpy().astype(np.float32)
    _tail_lbl  = data_tail['TargetDiff'].to_numpy().astype(np.float32)
    print('Pre-tokenization done.', flush=True)

    # Build fold_model once — reuse across folds, only reset weights each iteration
    with _strategy.scope():
        fold_model = MyHyperModel(_lstm_init_w, _finbert_init_w).build(best_hps[0])
    _fold_init_w = fold_model.get_weights()

    # ── Fold lr ───────────────────────────────────────────────────────────────
    # skip-tuner: hp default would be the search-space floor (1e-5), giving an
    # unusably small fold_lr after scaling — fall back to 1e-4 per spec.
    best_lr = 1e-4 if args.skip_tuner else (best_hps[0].get('lr') or 1e-4)
    fold_lr = best_lr * args.fold_lr_scale

    # Compile once with fold_lr before the loop — avoids per-fold Adam variable
    # allocation that accumulates GPU memory and causes OOM after ~100 folds.
    with _strategy.scope():
        fold_model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=fold_lr),
            loss='binary_crossentropy',
            metrics=['accuracy'],
        )

    # ── Prequential Platt calibration state ───────────────────────────────────
    # Fit per fold on strictly past folds' (logit, outcome) pairs — the outcome of
    # fold i is known at T+1 close, so it may only inform folds > i. Identity until
    # the pool has MIN_CAL_SAMPLES samples of both classes.
    MIN_CAL_SAMPLES = 30
    cal_logits_hist, cal_labels_hist = [], []

    li = []
    p_raws = []
    for i in range(len(data_tail) - 20):
        test_j = 19 + i          # label index; fold 0 → test_j=19

        # ── Refit on all available data (labels [min_seq, test_j)) ──────────────
        scaler2 = MinMaxScaler()
        scaler2.fit(_tail_feat[0:test_j])   # conservative: excludes test row

        refit_ds = make_expanding_dataset(
            _tail_feat, _tail_lbl, _tail_ids, _tail_am, _tail_tts, _tail_tm,
            j_end=test_j, scaler=scaler2, n_gpus=n_gpus,
        )

        # ── Weight retention or reset (task 3.3) ─────────────────────────────
        if args.no_retain_fold_weights:
            fold_model.set_weights(_fold_init_w)

        # ── Dynamic class weight per fold (tasks 4.1–4.2) ────────────────────
        if not args.no_class_weight:
            train_labels = _tail_lbl[5:test_j]
            n0 = int((train_labels == 0).sum())
            n1 = int((train_labels == 1).sum())
            n_total = n0 + n1
            cw = ({0: n_total / (2 * n0), 1: n_total / (2 * n1)}
                  if n0 > 0 and n1 > 0 else {0: 1.0, 1: 1.0})
            fold_model.fit(refit_ds, epochs=args.fold_epochs, verbose=0, class_weight=cw)
        else:
            fold_model.fit(refit_ds, epochs=args.fold_epochs, verbose=0)
        del refit_ds
        gc.collect()

        # ── Pass 3: Inference — full expanding context, transform-only for test row ─
        te_window = scaler2.transform(_tail_feat[0:test_j + 1]).astype(np.float32)
        test_inputs = (
            te_window.reshape(1, test_j + 1, len(FEATURE_COLS)),
            _tail_ids[test_j:test_j + 1],
            _tail_am [test_j:test_j + 1],
            _tail_tts[test_j:test_j + 1],
            _tail_tm [test_j:test_j + 1],
        )
        test_inputs_pred = tuple(np.tile(t, [n_gpus] + [1] * (t.ndim - 1)) for t in test_inputs)
        pred = fold_model.predict(test_inputs_pred, batch_size=n_gpus, verbose=0)[:1]
        li.append(pred)

        # ── Prequential Platt calibration (fit on past folds only) ───────────
        p_uncal   = float(pred[0][0])
        p_uncal_c = float(np.clip(p_uncal, 1e-6, 1 - 1e-6))
        logit_p   = float(np.log(p_uncal_c / (1 - p_uncal_c)))
        p_raw     = p_uncal
        if (not args.no_temperature_calibration
                and len(cal_labels_hist) >= MIN_CAL_SAMPLES
                and len(set(cal_labels_hist)) > 1):
            platt = LogisticRegression(max_iter=1000).fit(
                np.array(cal_logits_hist, dtype=np.float64).reshape(-1, 1),
                np.array(cal_labels_hist, dtype=int),
            )
            a_cal = float(platt.coef_[0][0])
            b_cal = float(platt.intercept_[0])
            p_raw = float(scipy.special.expit(a_cal * logit_p + b_cal))
        p_raws.append(p_raw)
        # Append AFTER predicting: fold i's own outcome never calibrates itself
        cal_logits_hist.append(logit_p)
        cal_labels_hist.append(int(_tail_lbl[test_j]))

        print(f'Folds remaining: {len(data_tail) - 20 - i}', flush=True)

    # ── Aggregate predictions (tasks 6.1–6.2) ────────────────────────────────
    li          = np.array(li)
    p_raws_arr  = np.array(p_raws, dtype=np.float32)
    y_PRED      = np.where(p_raws_arr > 0.5, 1, 0).astype(int)
    # Ground truth = signal rows' TargetDiff (next trading day's Diff)
    true_y      = data_tail.iloc[19:19 + len(y_PRED)]['TargetDiff'].to_numpy().astype(int)
    print(true_y)
    print(y_PRED)

    # ── Metrics and outputs ───────────────────────────────────────────────────
    print('Results on the test set:')
    cr  = classification_report(true_y, y_PRED, output_dict=True)
    acc = str(round(cr['accuracy'] * 100, 2))
    print(acc)

    crdf = pd.DataFrame(cr).transpose()
    print(crdf)
    crdf.to_csv(OUTPUT_INFO_DIR / f'classreport_{triker}_{trend}_{acc}{seed_tag}.csv')

    conf_matrix = confusion_matrix(true_y, y_PRED)
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    ax.matshow(conf_matrix, cmap=plt.cm.Blues, alpha=0.3)
    for ii in range(conf_matrix.shape[0]):
        for jj in range(conf_matrix.shape[1]):
            ax.text(x=jj, y=ii, s=conf_matrix[ii, jj], va='center', ha='center', size='xx-large')
    plt.xlabel('Predictions', fontsize=18)
    plt.ylabel('Actuals', fontsize=18)
    plt.title('Confusion Matrix', fontsize=18)
    plt.savefig(OUTPUT_INFO_DIR / f'{triker}_{trend}_{acc}{seed_tag}_confusionmatrix.png')
    plt.close()

    # signal_date = T (day we observe features), target_date = T+1 on the stock
    # calendar (day TargetDiff materialises) — from NextDate, not the next aligned row
    n_preds      = len(y_PRED)
    signal_dates = data_tail.iloc[19:19 + n_preds]['date'].values
    target_dates = data_tail.iloc[19:19 + n_preds]['NextDate'].values
    df_out = pd.DataFrame({
        '': np.arange(n_preds),
        'y_PRED': y_PRED,
        'p_raw': p_raws_arr,     # calibrated probability (task 6.3)
        'ground_truth': true_y,
        'signal_date': signal_dates,
        'target_date': target_dates,
        'dates': target_dates,   # kept for backward compatibility
    })
    print(df_out)
    df_out.to_csv(OUTPUT_INFO_DIR / f'new_prediction_{triker}_{trend}_{acc}{seed_tag}.csv', index=False)

    # ── Save last fold model ──────────────────────────────────────────────────
    with open(OUTPUT_INFO_DIR / f'{trend}_{triker}{acc}{seed_tag}.json', 'w') as f:
        f.write(fold_model.to_json())
    fold_model.save_weights(str(OUTPUT_INFO_DIR / f'{trend}_{triker}{acc}{seed_tag}.weights.h5'))
    print('Model saved.')


if __name__ == '__main__':
    main()
