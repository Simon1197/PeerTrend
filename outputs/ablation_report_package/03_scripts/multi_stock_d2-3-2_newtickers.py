import os
import glob
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['KERAS_BACKEND']='tensorflow'
import tensorflow as tf
tf.config.list_physical_devices('GPU')
tf.debugging.set_log_device_placement(False)
physical_devices = tf.config.experimental.list_physical_devices('GPU')
for device in physical_devices:
    tf.config.experimental.set_memory_growth(device, True)

# Explanation of code:
# Code prepares the environment, loads necessary data, and sets up parameters for subsequent analysis or forecasting of stock market trends, likely utilizing machine learning or statistical models.

#need train first model based on full time series data 26XX days

import math
import numpy as np
import time
import random
import sys
import pandas as pd
import psutil
import gc
from datetime import date
import datetime
from datetime import datetime,timedelta
import random
import time
# from matplotlib import pyplot
import matplotlib.pyplot as plt
import sys

import pandas as pd
from pandas.tseries.offsets import BDay
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas._libs import index

import tensorflow as tf

# import keras
from keras.models import Sequential
from keras.layers import Dense, LSTM, Dropout
from keras.layers import LSTM
from keras.layers import Dropout
# from keras.layers import *
# from tensorflow.keras.utils import to_categorical
from keras.callbacks import EarlyStopping
from keras.utils import to_categorical
from keras.layers import Conv1D,MaxPool1D,Bidirectional,LSTM,Dropout,TimeDistributed
from keras.layers import Dense,GlobalAveragePooling2D
from sklearn.linear_model import LinearRegression
from keras.layers import Conv1D,Flatten,MaxPooling1D,Bidirectional,LSTM,Dropout,TimeDistributed,MaxPool2D
from keras.layers import Dense,GlobalAveragePooling2D
from sklearn.preprocessing import StandardScaler
import sklearn.metrics as metrics
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error, precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV

# from google.colab import drive
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Activation, LSTM, GRU, SimpleRNN, Conv1D, Conv2D,TimeDistributed, MaxPooling1D, MaxPooling2D, Flatten, Dropout
from tensorflow.keras import optimizers, regularizers
from tensorflow.keras.callbacks import EarlyStopping

forecastingFlag = False
# epochsFirstIteration = 600
# epochsFollowingIterations = 200
epochsFirstIteration = 25  # ⬆️ Increased from 100 for better convergence with larger window
epochsFollowingIterations = 1  # ⬇️ Reduced from 50 to 5 for faster daily updates
numDaysToTest = 10
minTimeStepsWindow = 365

# Phase 1 learning rate. 0.01 drove the LSTM gates into saturation; override
# with CNN2D_PHASE1_LR=0.01 to reproduce the earlier runs.
learningRateInitial = float(os.environ.get('CNN2D_PHASE1_LR', '0.001'))
# LayerNormalization in front of the LSTM + gradient clipping (CNN2D_LSTM_NORM=0
# restores the earlier architecture).
_LSTM_NORM = os.environ.get('CNN2D_LSTM_NORM', '1') == '1'
_CLIPNORM = 1.0 if _LSTM_NORM else None
# CNN2D_LSTM_ARCH=time (default): one LSTM step per pooled time position of the
# conv map, projected to 64 dims, 64 LSTM units. 'chunk' = the earlier layout
# (flattened map cut into 16 arbitrary chunks of 640, 128 units).
_TIME_STEPS = os.environ.get('CNN2D_LSTM_ARCH', 'time') != 'chunk'
# CNN2D_LSTM_ARCH=none: ablation without the LSTM -- conv3 output is flattened
# and fed straight to the dense head.
_NO_LSTM = os.environ.get('CNN2D_LSTM_ARCH') == 'none'
# CNN2D_JOINT=1 (default): one model per ticker group, as in multi_stock.py --
# each ticker is an input channel (40, features, n_tickers) and the output
# layer has one sigmoid per ticker. CNN2D_JOINT=0 = one model per ticker.
# CNN2D_JOINT=pool: one single-channel model per group trained on the tickers'
# samples stacked together (one output; each ticker is predicted separately).
_POOL = os.environ.get('CNN2D_JOINT') == 'pool'
_JOINT = _POOL or os.environ.get('CNN2D_JOINT', '1') == '1'
# CNN2D_SEED=N: seed python / numpy / tensorflow (unset = unseeded, as before).
if os.environ.get('CNN2D_SEED'):
  tf.keras.utils.set_random_seed(int(os.environ['CNN2D_SEED']))
  print('Random seed:', os.environ['CNN2D_SEED'])
learningRateFollowingIterations = 0.001  # ⬆️ Decreased from 0.001 for stability

# ticker = 'aapl'
# tickers = ['aapl','tsla', 'amzn']
# tickers = ['vici', 'schw', 'sbux', 'pld', 'nvda', 'nflx', 'ndaq', 'jpm', 'jnj', 'ibm', 'goog', 'ebay', 'cvs', 'bio', 'amt', 'adbe', "amzn", 'atvi'] # ALL
#, 'msft', "aapl", "tsla"
# tickers = ['msft', "aapl", "tsla"]
# tickers = ['nflx','goog', 'atvi'] #comunication services
# tickers = ['sbux','ebay', "amzn"] #, "tsla"] #consumer discretionary
# tickers = ['nvda', 'ibm', 'adbe'] #, 'aapl'] #IT
# tickers = ['vici', 'pld', 'amt'] #real estate
# tickers = ['schw', 'ndaq', 'jpm'] #financials
# tickers = ['jnj', 'cvs', 'bio'] #health
# tickers = ['adbe', "ibm"]
# tickers = ['atvi', "goog", "nflx", "amzn", "ebay", "sbux", "jpm", "ndaq", "schw", "bio", "jnj", "cvs", "nvda", "amt"]
# tickers = ['pld', "vici"]

# Usage: python multi_stock_d2-3-2_newtickers.py TICKER[,TICKER...] [TREND]
#   TICKER  one or more tickers, comma-separated, e.g. amd or amd,avgo,ccl
#   TREND   'downtrend' or 'uptrend' (default: downtrend)
tickers = sys.argv[1].lower().split(',') if len(sys.argv) > 1 else ['amd']
trend = sys.argv[2].lower() if len(sys.argv) > 2 else 'downtrend'

# ---------------------------------------------------------------------------
# Window configuration -- experiment.env is the single source of truth (see
# baseline.py's _env() for the established read pattern; duplicated here
# rather than imported so this script stays runnable standalone via
# subprocess without pulling in baseline.py's TF/keras module state).
# ---------------------------------------------------------------------------
def _env(key, default):
  _env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'experiment.env')
  if os.path.exists(_env_path):
    with open(_env_path) as _f:
      for _line in _f:
        _line = _line.strip()
        if _line.startswith(f'{key}='):
          return _line.split('=', 1)[1].strip().strip('"')
  return default

DOWNTREND_SPLIT      = _env('DOWNTREND_SPLIT', '2022-01-01')
DOWNTREND_END        = _env('DOWNTREND_END', '2022-09-20')
DOWNTREND_WARMUP_END = _env('DOWNTREND_WARMUP_END', '2021-12-31')
UPTREND_START        = _env('UPTREND_START', '2022-09-21')
UPTREND_WARMUP_END   = _env('UPTREND_WARMUP_END', '2022-09-20')
SPLIT_DATE           = _env('SPLIT_DATE', '2024-07-01')

def _bulk_train_end(train_cutoff):
  # Phase-1 bulk pre-training cutoff: 3 months before the strict train_cutoff.
  # experiment.env has no dedicated key for this -- it's a script-local
  # offset, matching the historical -3-month gap (nothing else needs it).
  return (pd.Timestamp(train_cutoff) - pd.DateOffset(months=3)).strftime('%Y-%m-%d')

# Per-trend window config, consumed by every date-window site in this script.
phase1_config = {
  'uptrend': {
    'start': '2010-06-29',
    'end': _bulk_train_end(UPTREND_WARMUP_END),
    'test_start': UPTREND_START,
    'test_end': SPLIT_DATE,
    'train_cutoff': UPTREND_WARMUP_END,
  },
  'downtrend': {
    'start': '2010-06-29',
    'end': _bulk_train_end(DOWNTREND_WARMUP_END),
    'test_start': DOWNTREND_SPLIT,
    'test_end': DOWNTREND_END,
    'train_cutoff': DOWNTREND_WARMUP_END,
  },
}
phase1_cfg = phase1_config[trend]

text_threshold = 0.4

train_from_files = True

slicingFV = 40  # ⬆️ Increased from 20 to 40 (larger temporal context)
slicingFactor = slicingFV
noOfColumns = 18

# PATH = '/content/drive/My Drive/STOCKS FULL DATASET/'
import pathlib as _pl
_BASE = str(_pl.Path(__file__).resolve().parent)
PATH = _BASE + '/data/new/stocks/'
_NEWS = _BASE + '/data/new/news/'
_OUT = _BASE + '/outputs/stock_info/2dcnn/'
# Optional override so a re-run can write to a fresh folder instead of
# overwriting earlier results (default path above is unchanged when unset).
if os.environ.get('CNN2D_OUT_DIR'):
  _OUT = os.environ['CNN2D_OUT_DIR'].rstrip('/\\') + '/'
os.makedirs(_OUT, exist_ok=True)
# Optional: CNN2D_SAVE_VIZ=1 dumps models / LSTM states for visualize_layers.py
# into <_OUT>/viz_artifacts/ (nothing extra is written when unset).
_SAVE_VIZ = os.environ.get('CNN2D_SAVE_VIZ') == '1'
# Phase 2 window: expanding (default) or CNN2D_ROLL_MODE=fixed for the
# constant-length rolling window.
# CNN2D_ROLL_WINDOW=N: constant-length rolling window of exactly N training
# samples per day (implies fixed mode). Unset + fixed = the original
# minTimeStepsWindow rows (365 rows -> 326 samples).
_ROLL_WINDOW = int(os.environ.get('CNN2D_ROLL_WINDOW', '0'))
# CNN2D_FEATS=stationary: level-free inputs (returns, ratios to close, %B ...)
# instead of standardized raw price levels. Default (raw) = original inputs.
_STATIONARY = os.environ.get('CNN2D_FEATS', 'raw') == 'stationary'
_EXPANDING = os.environ.get('CNN2D_ROLL_MODE', 'expanding') != 'fixed' and not _ROLL_WINDOW
_VIZ = _OUT + 'viz_artifacts/'
if _SAVE_VIZ:
  os.makedirs(_VIZ, exist_ok=True)
# PATH = 'D:/2DCNN/stock_data/'

# drive.mount('/content/drive')

time_range_low = datetime.strptime(phase1_cfg['test_start'], '%Y-%m-%d').strftime('%Y/%m/%d')
time_range_high = datetime.strptime(phase1_cfg['test_end'], '%Y-%m-%d').strftime('%Y/%m/%d')

# The 2D-CNN never consumes any news signal: downstream logic only ever reads
# textPolarity[ticker]['Date'] (to build newDates, ~line 1267). Historically
# that date list came from textPolarity.csv, which silently coupled this
# price-only model to news coverage. Derive the date frame from the stock
# trading calendar instead -- no news files are read at all; the placeholder
# columns only preserve the downstream frame shape and are never used.
textPolarity={}
for i in tickers:
  _price_candidates = sorted(glob.glob(PATH + i.upper() + '/stocks_ts_' + i.upper() + '_*.csv'))
  price_path = max(_price_candidates, key=lambda p: os.path.getsize(p))
  cal_dates = pd.to_datetime(pd.read_csv(price_path, encoding='utf-8-sig')['date'])
  cal_dates = cal_dates[(cal_dates >= phase1_cfg['test_start']) & (cal_dates <= phase1_cfg['test_end'])]
  textPolarity[i] = pd.DataFrame({
      'Date': cal_dates.dt.strftime('%m/%d/%Y').values,
      'Highest Category': 'Neutral',
      'Polarity': 0.5,
      'PosOrNeg': 'Neutral',
  })
dfObserve={}
# dfObserve contains stocks
for i in tickers:
  # dfObserve[i] = pd.read_csv('/content/drive/My Drive/STOCKS FULL DATASET/' + i + '/stocks_ts_'+ i + '_' + time_range_low.replace('/','-') + '_' + time_range_high.replace('/','-') + '.csv',encoding = 'utf-8-sig')
    _candidates = sorted(glob.glob(PATH + i.upper() + '/stocks_ts_' + i.upper() + '_*.csv'))
    dfObserve[i] = pd.read_csv(max(_candidates, key=lambda p: os.path.getsize(p)), encoding='utf-8-sig')

filtered_df = {}
# Iterate through each key (ticker) in the dictionary
for ticker, df in dfObserve.items():
  # Normalize symbol to lowercase
  dfObserve[ticker]['symbol'] = df['symbol'].str.lower()
  # Always drop optional corporate action columns if present to enforce uniform feature count
  drop_cols = [c for c in ['splits', 'dividends'] if c in dfObserve[ticker].columns]
  if drop_cols:
    dfObserve[ticker] = dfObserve[ticker].drop(drop_cols, axis=1, errors='ignore')
  # Ensure datetime type
  dfObserve[ticker]['date'] = pd.to_datetime(dfObserve[ticker]['date'])
  
  # ✅ 保留全部資料用於初始訓練 2010-06-29 ~ 2022-09-20
  # 測試期間的篩選在後續 trainingData() 函數內進行，確保嚴格的時間邊界
  filtered_df[ticker] = dfObserve[ticker]
  
  print(f"{ticker}: {len(filtered_df[ticker])} rows ({filtered_df[ticker]['date'].min()} to {filtered_df[ticker]['date'].max()})")

# Consistency check: all tickers should now have identical column set (expected 17 features after removing 'date' & 'symbol')
base_cols = None
for ticker in tickers:
  current_cols = [c for c in dfObserve[ticker].columns if c not in ['date', 'symbol']]
  if base_cols is None:
    base_cols = current_cols
    print(f"Base feature columns ({len(base_cols)}): {base_cols}")
  else:
    if current_cols != base_cols:
      print(f"WARNING: Feature mismatch for {ticker}. Got {len(current_cols)} columns vs base {len(base_cols)}")
      print(f"{ticker} cols: {current_cols}")
    else:
      print(f"{ticker} feature columns OK ({len(current_cols)})")

for ticker, df in dfObserve.items():
    # Convert values in 'symbol' column to lowercase
    print(len(dfObserve[ticker].columns))
    print(dfObserve[ticker].columns)



dfObserve.keys()

# dfObserve['cvs']['splits']

names = list(dfObserve.keys())

for ticker in tickers:
  textPolarity[ticker]['Date'] = pd.to_datetime(textPolarity[ticker]['Date'], errors='coerce').dt.strftime('%Y-%m-%d')

textPolarity[names[0]]

dfObserve[names[0]].loc[phase1_cfg['test_start']:phase1_cfg['test_end']]

import pandas as pd

for ticker in tickers:

  # Convert date columns to datetime objects if needed
  textPolarity[ticker]['Date'] = pd.to_datetime(textPolarity[ticker]['Date'])
  dfObserve[ticker]['date'] = pd.to_datetime(dfObserve[ticker]['date'])

  # newDates (below, ~line 1237) is built from textPolarity[ticker]['Date'],
  # so whatever survives here IS the set of trading days this ticker gets
  # scored on. The original inner-join intersected news dates with price
  # dates -- any trading day with no matching news headline silently
  # vanished from the study, and different tickers' news archives have
  # different gaps (holidays, sparser older scrapes), making day-counts
  # inconsistent across tickers. Every trading day must stay in scope
  # regardless of news coverage, so instead: keep every price date, and for
  # any date missing a news row, carry forward the most recent prior day's
  # sentiment (no news that day is itself informative -- nothing changed
  # sentiment-wise -- not a reason to drop the trading day).
  # Some price files' actual content spans years beyond what their filename
  # suggests (e.g. ATVI's "..._2021-1-4_2022-9-20.csv" in fact holds
  # 2010-2023 data) -- restrict to the study range so forward-fill only
  # operates where it's meaningful, instead of trying to backfill a decade
  # of pre-history that predates any news coverage.
  price_dates = pd.Series(sorted(dfObserve[ticker]['date'].unique()))
  price_dates = price_dates[(price_dates >= time_range_low.replace('/', '-')) &
                             (price_dates <= time_range_high.replace('/', '-'))]
  tp = textPolarity[ticker].dropna(subset=['Date']).drop_duplicates(subset=['Date']).set_index('Date').sort_index()
  missing = price_dates[~price_dates.isin(tp.index)]
  if len(missing):
    print(f'{ticker}: {len(missing)} price date(s) with no textPolarity entry -- forward-filling sentiment')
    tp = tp.reindex(tp.index.union(price_dates)).sort_index()
    tp[['Highest Category', 'Polarity', 'PosOrNeg']] = tp[['Highest Category', 'Polarity', 'PosOrNeg']].ffill()
    still_missing = tp.loc[price_dates, 'Polarity'].isna()
    if still_missing.any():
      # Only possible if a trading day precedes ALL available news.
      print(f'{ticker}: WARNING {still_missing.sum()} date(s) had no prior news -- back-filling instead')
      tp[['Highest Category', 'Polarity', 'PosOrNeg']] = tp[['Highest Category', 'Polarity', 'PosOrNeg']].bfill()
  textPolarity[ticker] = tp.loc[price_dates].reset_index().rename(columns={'index': 'Date'})

# dfObserve['goog']

def str_time_prop(start, end, time_format, prop):
  stime = time.mktime(time.strptime(start, time_format))
  etime = time.mktime(time.strptime(end, time_format))
  ptime = stime + prop * (etime - stime)
  return time.strftime(time_format, time.localtime(ptime))

def random_date(start, end, prop):
  return str_time_prop(start, end, '%Y/%m/%d', prop)

bdays=BDay()
def is_business_day(date):
  return date == date + 0*bdays

cal = USFederalHolidayCalendar()
holidays = cal.holidays(start=time_range_low, end=time_range_high).to_pydatetime()
print(holidays[0])
# np.append(holidays,datetime(2022, 6, 20))
print(holidays[-2])
for i in range(len(holidays)):
  holidays[i] = holidays[i].date()

print(holidays[-3])

def genRandTestDays(numbOfDays):
  daysList = []
  while len(daysList) < numbOfDays:
    tempDay = datetime.strptime(random_date(time_range_low, time_range_high, random.random()),'%Y/%m/%d').date()
    if(is_business_day(tempDay)):
      if(tempDay not in holidays):
        checkIfNew = daysList.count(tempDay)  # 修正：定義 checkIfNew 變數
        if(checkIfNew == 0):
          daysList.append(tempDay)

  daysList.sort()
  print(len(daysList))
  return daysList

# print(daysOfInterest)

# print(dfObserve.index)

# testDay = []
testDf={}
for i in tickers:
 testDf[i] = dfObserve[i]
 testDf[i] = testDf[i].set_index(['date','symbol'],append=False)
 dfObserve[i] = dfObserve[i].set_index(['date','symbol'],append=False)

# print(testDf.index)

# tempArr = []
# for j in range(len(daysOfInterest)):
#   print(daysOfInterest[j])
#   tempArr.append(testDf.loc[daysOfInterest[j].strftime("%Y-%m-%d")])
# testDay.append(tempArr)

closing_only={}
for i in tickers:
 closing_only[i] = dfObserve[i][["close"]]
encoder_closing = StandardScaler()
# # print(closing_only)
for i in tickers:
 closing_only[i] = encoder_closing.fit_transform(closing_only[i])

# type(closing_only[names[1]])  # notebook debug residue, unsafe with <2 tickers

scaled={}
for i in tickers:
 scaled[i] = dfObserve[i].copy()

encoder_standard = StandardScaler()
for i in tickers:
 scaled[i].iloc[:,0:] = encoder_standard.fit_transform(scaled[i].iloc[:,0:])

#dfObserve = scaled

def _stationary_features(df):
  """
  CNN2D_FEATS=stationary: replace the price-level inputs with level-free ones.
  Column names/positions are kept (the model still sees 17 features); only
  backward-looking values are used. NextDayClose is left untouched.
  """
  out = df.copy()
  c, pc = df['close'], df['PrevDayClose']
  up, mid, lo = df['Upper Band'], df['Middle Band'], df['Lower Band']
  logv = np.log1p(df['volume'].astype(float))
  out['low'] = df['low'] / c - 1
  out['close'] = c / pc - 1                      # daily return
  out['high'] = df['high'] / c - 1
  out['volume'] = logv - logv.rolling(20).mean()
  out['open'] = df['open'] / pc - 1              # overnight gap
  out['adjclose'] = c / c.shift(5) - 1           # 5-day return
  for col in ['12-Day EMA', '26-Day EMA', 'MACD']:
    out[col] = df[col] / c
  out['SAR'] = df['SAR'] / c - 1
  out['Upper Band'] = (up - lo) / mid            # band width
  out['Middle Band'] = c / mid - 1
  out['Lower Band'] = (c - lo) / (up - lo)       # %B
  out['PrevDayClose'] = c / c.shift(20) - 1      # 20-day return
  return out.replace([np.inf, -np.inf], np.nan)

def scalingFunc(dfObserve, train_end_date=None):
  """
  修正版本：避免資料洩漏
  只使用訓練期間的資料來fit scaler
  使用 StandardScaler 進行標準化 (mean=0, std=1)
  """
  if _STATIONARY:
    raw_close_train = dfObserve[["close"]] if train_end_date is None else \
        dfObserve[dfObserve.index.get_level_values('date') <= train_end_date][["close"]]
    encoder_closing = StandardScaler()
    encoder_closing.fit(raw_close_train)
    feats = _stationary_features(dfObserve)
    train_data = feats if train_end_date is None else \
        feats[feats.index.get_level_values('date') <= train_end_date]
    scaled = feats.copy()
    encoder_all = StandardScaler()
    encoder_all.fit(train_data.iloc[:,0:])
    scaled.iloc[:,0:] = encoder_all.transform(scaled.iloc[:,0:])
    cols = [col for col in scaled.columns[:noOfColumns] if col != 'NextDayClose']
    scaled[cols] = scaled[cols].clip(-5, 5)
    assert not scaled[cols].iloc[33:].isna().any().any(), 'NaN in stationary features'
    return [scaled, encoder_closing]

  if train_end_date is not None:
    # 只使用訓練期間的資料來fit scaler
    train_data = dfObserve[dfObserve.index.get_level_values('date') <= train_end_date]
  else:
    train_data = dfObserve
  
  # 用訓練資料fit scaler (僅closing prices)
  closing_only_train = train_data[["close"]]
  encoder_closing = StandardScaler()
  encoder_closing.fit(closing_only_train)
  
  # 全量資料標準化處理
  scaled = dfObserve.copy()
  encoder_all = StandardScaler()
  encoder_all.fit(train_data.iloc[:,0:])
  scaled.iloc[:,0:] = encoder_all.transform(scaled.iloc[:,0:])

  return [scaled, encoder_closing]

def trainData(testDay,slicingFactor):
  X_train = []
  y_train = []

  X_test = []
  X_testOne = []

  testDay = testData[testData['date'] == testDay].index[0]
  tempDf = testData.drop(['date', 'symbol'], axis=1)
  # tempDf = testData.drop(['splits', 'date', 'symbol'], axis=1)
  # X_testDay = tempDf[tempDf['date'] == daysOfInterest[0]].index[0]

  # tempDf = tempDf.drop('date', axis=1)
  for i in range(testDay-slicingFactor, testDay):
    X_test.append(tempDf[i:slicingFactor+i])
  X_testOne.append(X_test[1])
  X_test = np.array(X_testOne)

  # print(tempDf)
  for i in range(slicingFactor, testDay-slicingFactor):
    X_train.append(tempDf[i:slicingFactor+i])
    y_train.append(allLabels[i])
    # print(X_train)
  X_train, y_train = np.array(X_train), np.array(y_train)

  return(X_train,y_train,X_test)

#@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
def trainData(testDay, slicingFactor, testData, ticker):
    X_train = []
    y_train = []

    X_test = []
    X_testOne = []

    testDayIndex = testData.index[testData['date'] == testDay][0]
    if 'dividends' in testData.columns and 'splits' in testData.columns and 'date' in testData.columns and 'symbol' in testData.columns:
        if ticker == 'AAAAAAA':
            tempDf = testData.drop(['dividends', 'splits', 'date', 'symbol'], axis=1)
        else:
            tempDf = testData.drop(['splits', 'date', 'symbol'], axis=1)
    else:
        tempDf = testData

    for i in range(testDayIndex - slicingFactor, testDayIndex):
        X_test.append(tempDf.iloc[i:i + slicingFactor].values)
    X_testOne.append(X_test[1])
    X_test = np.array(X_testOne)

    for i in range(slicingFactor, testDayIndex - slicingFactor):
        X_train.append(tempDf.iloc[i:i + slicingFactor].values)
        y_train.append(allLabels[i])
    X_train, y_train = np.array(X_train), np.array(y_train)

    return X_train, y_train, X_test

# def getXtest(testDay,slicingFactor):
#   X_test = []
#   X_testOne = []
#   Y_test_closing_only = []

#   # print(testDay)

#   #testDay = testData[testData.get_level_values(level = 'date') == testDay].index
#   testDay = datetime.strftime(testDay, '%-m/%-d/%Y')
#   # print(testDay)
#   # print(type(testDay))
#   # print(testDay)
#   # print(type(testData['date'][0]))
#   # print(testData[ticker][testData[ticker]['date'] == testDay])
#   # print(testData[ticker][testData[ticker]['date'] == testDay].index.values)
#   # print(testData[ticker]['date'])
#   testDay = testData[ticker][testData[ticker]['date'] == testDay].index[0]
#   # print(testDay)
#   # print(np.shape(testDay))
#   #####dividends
#   # print(testDay)

#   tempDf = testData[ticker].drop(['splits', 'date', 'symbol'], axis=1)
#   # print(tempDf)
#   # tempDf = testData.drop(['dividends', 'splits', 'symbol'], axis=1)
#   # print(tempDf)
#   # print('1')
#   print(len(tempDf))
#   for i in range(testDay-slicingFactor, testDay):
#     # print('testday-sf',testDay-slicingFactor)
#     X_test.append(tempDf[i:slicingFactor+i])
#     Y_test_closing_only.append(tempDf['close'][i])
#     # print(tempDf['close'][i])
#   # print('shape of x_test',np.shape(X_test))
#   # print(X_test[0])
#   # print(X_test[1])
#   X_testOne.append(X_test[0]) ##0 current day excluded, 1 included
#   X_test = np.array(X_testOne)
#   # print('shape x_testone',np.shape(X_testOne))
#   # print()
#   return(X_test,Y_test_closing_only)

import numpy as np
from datetime import datetime

def getXtest(testDay, slicingFactor):
    X_test = []
    Y_test_closing_only = []

    testDay_str = datetime.strftime(testDay, '%Y-%m-%d')
    filtered_data = testData[ticker]['close'][testData[ticker]['date'] == testDay_str]

    if filtered_data.empty:
        print(f"No data found for date {testDay_str}")
        return None, None  # Handle according to your use case

    testDay_index = filtered_data.index[0]

    tempDf = testData[ticker].copy()  # Create a copy to avoid modifying the original DataFrame

    tempDf = tempDf.drop(['date', 'symbol'], axis=1).reset_index(drop=True)

    start_index = max(0, testDay_index - slicingFactor)  # Ensure start index is not negative

    for i in range(start_index, testDay_index):
        X_test.append(tempDf.iloc[i:slicingFactor+i])
        Y_test_closing_only.append(tempDf['close'].iloc[i])

    X_test = np.array([X_test[0]]) if X_test else np.array([])  # Handle empty X_test case

    return X_test, Y_test_closing_only

#@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
import numpy as np
from datetime import datetime

def getXtest(testDay, slicingFactor):
    X_test = []
    Y_test_closing_only = []

    testDay_str = datetime.strftime(testDay, '%Y-%m-%d')
    filtered_data = testData[ticker]['close'][testData[ticker]['date'] == testDay_str]

    if filtered_data.empty:
        print(f"No data found for date {testDay_str}")
        return None, None  # Handle according to your use case

    testDay_index = filtered_data.index[0]

    tempDf = testData[ticker].copy()  # Create a copy to avoid modifying the original DataFrame

    columns_to_drop = ['date', 'symbol']
    if 'splits' in tempDf.columns:
        columns_to_drop.append('splits')
    if 'dividends' in tempDf.columns:
        columns_to_drop.append('dividends')

    tempDf = tempDf.drop(columns_to_drop, axis=1).reset_index(drop=True)

    start_index = max(0, testDay_index - slicingFactor)  # Ensure start index is not negative

    for i in range(start_index, testDay_index):
        X_test.append(tempDf.iloc[i:slicingFactor+i])
        Y_test_closing_only.append(tempDf['close'].iloc[i])

    X_test = np.array([X_test[0]]) if X_test else np.array([])  # Handle empty X_test case

    return X_test, Y_test_closing_only



# def scheduler(epoch,lr):
#   if epoch< 10:
#     return lr
#   else:
#     return lr* tf.math.exp(-0.1)

import tensorflow as tf

def scheduler(epoch, lr):
    if epoch < 12:
        return float(lr)  # Ensure it's explicitly a float
    else:
        # Calculate the adjusted learning rate and ensure it's a float
        adjusted_lr = lr * tf.math.exp(-0.1)
        return float(adjusted_lr.numpy())  # Convert TensorFlow tensor to a float

def walk_forward_splits(X, y, train_size, val_size, step=None):
    """
    Walk-forward validation for time series data.
    
    Generates chronological train/validation splits without shuffling.
    Each split trains on a window of past data and validates on the next period.
    
    Args:
        X: Input features array (samples, ...)
        y: Target labels array (samples, ...)
        train_size: Number of samples in training window
        val_size: Number of samples in validation window
        step: Number of samples to move forward for next split (default: val_size)
    
    Yields:
        Tuple of (X_train, y_train, X_val, y_val) for each window
    """
    n = X.shape[0]
    if step is None:
        step = val_size
    start = 0
    while True:
        train_end = start + train_size
        val_end = train_end + val_size
        if val_end > n:
            break
        yield (X[start:train_end], y[start:train_end],
               X[train_end:val_end], y[train_end:val_end])
        start += step


seq_len=1

# def trainingData(trainingDays,slicingFactor,startingDay=False):
#   X_train = []
#   y_train = []
#   classes = []

#   trainIDs = []
#   classesIDs = []

#   symbol = ticker
#   print('train',trainingDays[0])
#   # print('1',trainingDays[0] )
#   # testData[ticker][testData[ticker]['date']=datetime.strftime(testData[ticker][testData][ticker]['date']],'%-m-%-d-%Y')

#   # trainingDays[0] = datetime.strftime(trainingDays[0], '%-m/%-d/%Y')
#   trainingDays[0] = datetime.strftime(trainingDays[0], '%Y-%m-%d')
#   print('train',trainingDays[0])

#   print(f'testData[ticker]: {testData[ticker]}')
#   upperBound = testData[ticker][testData[ticker]['date'] == trainingDays[0]]
#   print(f'upperBound: {upperBound}')
#   upperBound = upperBound.index[0]

#   if (startingDay):
#     # sliceFrom = testData[ticker][testData[ticker]['date'] == datetime.strftime(startingDay, '%-m/%-d/%Y')].index[0]
#     sliceFrom = testData[ticker][testData[ticker]['date'] == datetime.strftime(startingDay, '%Y-%m-%d')].index[0]

#     # We ensure at least minTimeStepsWindow windows if the current date is too close to the previous test date, which would cause overfiting on very few windows
#     if ((upperBound-sliceFrom) < minTimeStepsWindow):
#       sliceFrom = upperBound - minTimeStepsWindow
#   else:
#     sliceFrom = 0
#   a=str(startingDay)
#   print("startingDay: " + str(startingDay))
#   print("sliceFrom: " + str(sliceFrom))

#   # TODO: This for loop actually appends a single entry and should be fixed
#   for i in range(len(trainingDays)):
#     print(type(trainingDays[i]))
#     print(scaled[ticker].loc[trainingDays[i],symbol]['PrevDayTrend'])
#     trainIDs.append(testData[ticker][testData[ticker]['date'] == trainingDays[i]].index[0])
#     # print("AAAA")
#     # print(scaled["date"])
#     # print(scaled[scaled['date'] == trainingDays[i]])
#     classesIDs.append(scaled[ticker].loc[trainingDays[i],symbol]['PrevDayTrend'])
#     # WARNING :ASSUMES SINGLE STOCK IN SCALED

#   print(len(classesIDs))


#   # tempDf = testData[ticker].drop(['splits', 'date', 'symbol'], axis=1)
#   # tempDf = testData[ticker].drop(['date', 'symbol', 'splits'], axis=1) if 'splits' in testData[ticker].columns else testData[ticker].drop(['date', 'symbol'], axis=1)
#   tempDf = testData[ticker].drop(['date', 'symbol'] + (['splits'] if 'splits' in testData[ticker].columns else []) + (['dividends'] if 'dividends' in testData[ticker].columns else []), axis=1)
#   print(len(allLabels[ticker]))
#   print(len(y_train))
#   print(len(X_train))
#   print('train id',len(trainIDs))
#   for j in range(len(trainIDs)):
#     print('sssss')
#     print(trainIDs[j])
#     for i in range(sliceFrom, trainIDs[j]-1):
#       X_train.append(tempDf[i:slicingFactor+i])
#       #
#       y_train.append(allLabels[ticker][i])
#       classes.append(gtLabelsAll[ticker][i])

#   X_train, y_train = np.array(X_train), np.array(y_train)
#   classes = np.array(classes)
#   print(X_train.shape)

#   X_train_full = tempDf[sliceFrom:trainIDs[0]-1]
#   print(X_train_full.shape)

#   #return(X_train,y_train)
#   return(X_train,classes,y_train,X_train_full,a)

def trainingData(trainingDays, slicingFactor, current_ticker, startingDay=False, rolling=False, anchorDay=None):
    """
    修正版本：確保嚴格的時間邊界，避免資料洩漏

    rolling=False: training windows stop at the fixed train_cutoff (Phase 1).
    rolling=True : walk-forward. trainingDays[0] is the test day t; windows may
                   end on day t-1 at the latest, whose label (close(t) >
                   close(t-1)) is already known when predicting day t+1.
    anchorDay    : with rolling=True, expanding window. The start stays fixed at
                   minTimeStepsWindow rows before anchorDay (the first test day)
                   while the end moves forward, so one sample is added per day.
    """
    X_train = []
    y_train = []
    classes = []

    trainIDs = []
    classesIDs = []

    # Use the passed ticker parameter instead of global variable
    symbol = current_ticker
    print('train', trainingDays[0])

    # Format date correctly
    trainingDays[0] = datetime.strftime(trainingDays[0], '%Y-%m-%d')
    print('train', trainingDays[0])

    print(f'testData[current_ticker]: {testData[current_ticker]}')

    try:
        # <= (not ==): trainingDays[0] may fall on a non-trading day (e.g. a
        # holiday), matching the nearest-at-or-before lookup already used for
        # train_cutoff_index below.
        upperBound = testData[current_ticker][testData[current_ticker]['date'] <= trainingDays[0]]
        print(f'upperBound: {upperBound}')
        upperBound = upperBound.index[-1]
    except IndexError:
        print(f"No entry found in testData for date {trainingDays[0]}")
        return

    # 設定訓練資料的起始點，確保不會洩漏未來資訊
    if startingDay:
        try:
            sliceFrom = testData[current_ticker][testData[current_ticker]['date'] == datetime.strftime(startingDay, '%Y-%m-%d')].index[0]
            if (upperBound - sliceFrom) < minTimeStepsWindow:
                sliceFrom = upperBound - minTimeStepsWindow
        except IndexError:
            print(f"No entry found in testData for startingDay {startingDay}")
            return
    else:
        sliceFrom = 0

    # 根據trend設定嚴格的訓練資料截止日期
    train_cutoff_date = phase1_cfg['train_cutoff']

    try:
        train_cutoff_index = testData[current_ticker][testData[current_ticker]['date'] <= train_cutoff_date].index[-1]
        # 確保不超過訓練資料的截止日期
        if not rolling:
            upperBound = min(upperBound, train_cutoff_index)
    except IndexError:
        print(f"No data found before train_cutoff_date {train_cutoff_date}")
        return

    if rolling and anchorDay:
        anchor_index = testData[current_ticker][testData[current_ticker]['date'] <= datetime.strftime(anchorDay, '%Y-%m-%d')].index[-1]
        sliceFrom = max(0, anchor_index - minTimeStepsWindow)
    elif rolling and startingDay and _ROLL_WINDOW:
        sliceFrom = max(0, upperBound - (_ROLL_WINDOW + slicingFactor - 1))

    print("startingDay: " + str(startingDay))
    print("sliceFrom: " + str(sliceFrom))
    print("train_cutoff_date: " + train_cutoff_date)
    print("upperBound (after cutoff): " + str(upperBound))

    for i in range(len(trainingDays)):
        try:
            print(type(trainingDays[i]))
            print(scaled[current_ticker].loc[trainingDays[i], symbol]['PrevDayTrend'])
            trainIDs.append(testData[current_ticker][testData[current_ticker]['date'] == trainingDays[i]].index[0])
            classesIDs.append(scaled[current_ticker].loc[trainingDays[i], symbol]['PrevDayTrend'])
        except KeyError:
            print(f"Data for {trainingDays[i]} not found in scaled or testData")
            continue

    print(len(classesIDs))

    tempDf = testData[current_ticker].drop(
        ['date', 'symbol'] +
        (['splits'] if 'splits' in testData[current_ticker].columns else []) +
        (['dividends'] if 'dividends' in testData[current_ticker].columns else []),
        axis=1
    )
    print(len(allLabels[current_ticker]))
    print(len(y_train))
    print(len(X_train))
    print('train id', len(trainIDs))

    # 嚴格的時間邊界：只使用截止日期之前的資料進行訓練
    for j in range(len(trainIDs)):
        print('sssss')
        print(trainIDs[j])

    # 確保訓練資料不超過指定的截止日期
    # (independent of trainIDs -- trainIDs/classesIDs above are diagnostic
    # only; hoisted out of that loop so an empty trainIDs, e.g. because
    # trainingDays[0] lands on a non-trading day, doesn't leave this unset)
    if rolling:
        # upperBound is the test day's own row: the last window ends on the row
        # before it, so the test day's (still unknown) label is never used.
        safe_upper_bound = upperBound
    else:
        safe_upper_bound = min(upperBound - slicingFactor, train_cutoff_index - slicingFactor)

    for i in range(sliceFrom, safe_upper_bound):
      if i + slicingFactor <= safe_upper_bound:  # 確保序列不會包含測試期間的數據
        # 片段結尾對齊標籤
        end_idx = i + slicingFactor - 1
        X_train.append(tempDf[i:slicingFactor + i])
        y_train.append(allLabels[current_ticker][end_idx])
        classes.append(gtLabelsAll[current_ticker][end_idx])

    X_train, y_train = np.array(X_train), np.array(y_train)
    classes = np.array(classes)
    print(f"Final X_train shape: {X_train.shape}")
    print(f"Final y_train shape: {y_train.shape}")

    if len(X_train) > 0:
        X_train_full = tempDf[sliceFrom:safe_upper_bound]
        print(f"X_train_full shape: {X_train_full.shape}")
    else:
        X_train_full = np.array([])
        print("Warning: No training data generated!")

    return X_train, classes, y_train, X_train_full, str(startingDay)

def runCalculations(actual,predictions):
  mae = metrics.mean_absolute_error(actual, predictions)
  mse = metrics.mean_squared_error(actual, predictions)
  rmse = np.sqrt(mse) # or mse**(0.5)
  r2 = metrics.r2_score(actual,predictions)

  mape = mean_absolute_percentage_error(actual, predictions)

  return [mae, mse, rmse, r2, mape]

len(tickers)

def _chronological_validation_split(X_train, y_train, validation_fraction=0.15):
  validation_size = max(1, int(len(X_train) * validation_fraction))
  if len(X_train) - validation_size < 1:
    return X_train, y_train, None, None
  return (X_train[:-validation_size], y_train[:-validation_size],
          X_train[-validation_size:], y_train[-validation_size:])

def trainModel_CNN(X_train,y_train,epochs,model=False, batch_size=2, **kwargs):
  verbose = 1  # Logic fix: Show progress bar

  if (model==False):
    print('X_train',X_train.shape[1])
    print('X_train 2',X_train.shape[2])
    print('y_train',y_train.shape[0])
    n_timesteps, n_features, n_outputs = X_train.shape[1], X_train.shape[2], 1# y_train.shape[0]
    print(n_timesteps)

    # 動態獲取實際的 ticker 數量（從 X_train 的最後一維）
    num_tickers_in_batch = X_train.shape[3] if len(X_train.shape) == 4 else 1

    # 2DCNN
    model = Sequential()

    conv2d_layer = Conv2D(filters=64, kernel_size=(3, 3), padding='same', activation='relu',
                          input_shape=(40, X_train.shape[2], num_tickers_in_batch),
                          kernel_regularizer=regularizers.l2(0.0001))  # ✨ Added L2 regularization

    model.add(conv2d_layer)
    print('0',model.output_shape)
    model.add(BatchNormalization())  # ✨ Moved BN before Dropout/Pool (or after conv before pool)
    model.add(MaxPooling2D((2, 2)))
    model.add(Dropout(0.3))  
    
    model.add(Conv2D(filters=128, kernel_size=(3, 3), padding='same', activation='relu',
                     kernel_regularizer=regularizers.l2(0.0001)))  # ✨ Added L2
    model.add(BatchNormalization()) # ✨ Moved BN before Dropout
    model.add(MaxPooling2D((2, 2)))
    model.add(Dropout(0.3))
    
    model.add(Conv2D(filters=256, kernel_size=(3, 3), padding='same', activation='relu',
                     kernel_regularizer=regularizers.l2(0.0001)))  # ✨ Added L2
    print('1',model.output_shape)
    
    model.add(Flatten())
    print('2',model.output_shape)
    
    if _NO_LSTM:
      print('3 (no LSTM, ablation)',model.output_shape)
    else:
      # --- LSTM Layer ---
      # Reshape flattened features into sequences for LSTM processing
      # We'll use a simple approach: treat features as time steps
      from keras.layers import Reshape
      lstm_units = 64 if _TIME_STEPS else 128
      flattened_size = model.output_shape[1]
      # Reshape to (batch, timesteps, features_per_timestep)
      # Use a reasonable split, e.g., 16 timesteps
      timesteps = 16
      if _TIME_STEPS:
          # Flatten is row-major over (time, feature, channel), so splitting on
          # the conv map's time dimension keeps each step to one time position.
          timesteps = model.layers[-2].output.shape[1]
      features_per_timestep = flattened_size // timesteps
      model.add(Reshape((timesteps, features_per_timestep)))
      if _LSTM_NORM:
          # conv3's raw ReLU output is unbounded and saturated every LSTM gate
          model.add(tf.keras.layers.LayerNormalization())
      if _TIME_STEPS:
          model.add(Dense(64))  # per-step projection: 1024 -> 64
      print('3 (after reshape for LSTM)',model.output_shape)
    
      # LSTM layer with dropout for regularization
      model.add(LSTM(lstm_units, dropout=0.2))  # (batch, lstm_units)
      print('4 (after LSTM)',model.output_shape)
    
    # --- Head ---
    model.add(Dense(256, activation='relu', kernel_regularizer=regularizers.l2(0.0001)))
    model.add(Dropout(0.3))
    
    # 動態輸出層：根據實際 ticker 數量
    model.add(Dense(num_tickers_in_batch, activation='sigmoid'))

  # Compile 和訓練邏輯對所有模型都適用（無論新建或已存在）
  X_fit, y_fit, X_val, y_val = (
      _chronological_validation_split(X_train, y_train) if epochs > 1
      else (X_train, y_train, None, None)
  )
  validation_data = (X_val, y_val) if X_val is not None else None
  monitor = 'val_loss' if validation_data is not None else 'loss'
  es = tf.keras.callbacks.EarlyStopping(
      monitor=monitor,
      patience=5,  # ⬆️ Reduced patience from 25 to 15 (stop sooner if not improving)
      min_delta=1e-4,  # ✨ Only count improvement if loss decreases by 0.0001
      restore_best_weights=True,  # ✨ Restore weights from best epoch
      verbose=1
  )
  lr = tf.keras.callbacks.LearningRateScheduler(scheduler)

  # Compile checks
  # Compile checks
  # Use try-except to safely check for optimizer existence
  has_optimizer = False
  try:
      if model.optimizer is not None:
          has_optimizer = True
  except AttributeError:
      pass

  if not has_optimizer:
      loss=tf.keras.losses.BinaryCrossentropy()
      myopt=tf.keras.optimizers.Adam(learning_rate=learningRateInitial, clipnorm=_CLIPNORM)
      model.compile(loss=loss, optimizer=myopt, metrics=['mse'])
      print(model.summary())

  print('shape',X_train.shape[1])
  print('x shape 2',X_train.shape[2])
  print('shape y',y_train.shape)
  print('X_train shape before fit:', X_train.shape)
  print('y_train shape before fit:', y_train.shape)
  
  # 確保 y_train 的形狀與模型輸出匹配
  if len(y_train.shape) == 1:
    y_train = y_train.reshape(-1, 1)  # (batch,) -> (batch, 1)
  if len(y_fit.shape) == 1:
    y_fit = y_fit.reshape(-1, 1)
  if y_val is not None and len(y_val.shape) == 1:
    y_val = y_val.reshape(-1, 1)
  if y_val is not None:
    validation_data = (X_val, y_val)

  print(f"DEBUG: y_train min={np.min(y_train)}, max={np.max(y_train)}, mean={np.mean(y_train)}")
  
  # X_train 已經是正確的形狀 (batch, 40, features, num_tickers)，不需要 expand_dims
  fit_kwargs = {'validation_data': validation_data} if validation_data is not None else {}
  if 'class_weight' in kwargs:
      print("Using class weights for training")
      model.fit(X_fit, y_fit, epochs=epochs,batch_size=batch_size, callbacks=[es,lr], verbose=verbose, shuffle=False, class_weight=kwargs['class_weight'], **fit_kwargs)
  else:
      model.fit(X_fit, y_fit, epochs=epochs,batch_size=batch_size, callbacks=[es,lr], verbose=verbose, shuffle=False, **fit_kwargs)
  return model

def trainModel_CNN2(X_train,y_train,epochs,model=False,batch_size=2):
  verbose = 1 # Logic fix: Show progress bar
  if (model==False):
    myopt=tf.keras.optimizers.Adam(learning_rate=learningRateFollowingIterations, clipnorm=_CLIPNORM)
    print('X_train',X_train.shape[1])
    print('X_train 2',X_train.shape[2])
    print('y_train',y_train.shape[0])
    n_timesteps, n_features, n_outputs = X_train.shape[1], X_train.shape[2], 1  # y_train.shape[0]
    print(n_timesteps)

    # 動態獲取實際的 ticker 數量（從 X_train 的最後一維）
    num_tickers_in_batch = X_train.shape[3] if len(X_train.shape) == 4 else 1

    # 2DCNN with improved regularization
    model = Sequential()

    conv2d_layer = Conv2D(filters=64, kernel_size=(3, 3), padding='same', activation='relu',
                          input_shape=(40, X_train.shape[2], num_tickers_in_batch),
                          kernel_regularizer=regularizers.l2(0.0001))  # ✨ Added L2

    model.add(conv2d_layer)
    print('0',model.output_shape)
    # model.add(BatchNormalization()) # Optional for first layer if using standardized input
    model.add(MaxPooling2D((2, 2)))
    # model.add(Dropout(0.3))
    
    model.add(Conv2D(filters=128, kernel_size=(3, 3), padding='same', activation='relu',
                     kernel_regularizer=regularizers.l2(0.0001)))  # ✨ Added L2
    model.add(BatchNormalization()) # ✨ Added BN
    model.add(MaxPooling2D((2, 2)))
    model.add(Dropout(0.3))  # ✨ Added Dropout
    
    model.add(Conv2D(filters=256, kernel_size=(3, 3), padding='same', activation='relu',
                     kernel_regularizer=regularizers.l2(0.0001)))  # ✨ Added L2
    print('1',model.output_shape)
    
    model.add(Flatten())
    print('2',model.output_shape)
    
    if _NO_LSTM:
      print('3 (no LSTM, ablation)',model.output_shape)
    else:
      # --- LSTM Layer ---
      # Reshape flattened features into sequences for LSTM processing
      from keras.layers import Reshape
      lstm_units = 64 if _TIME_STEPS else 128
      flattened_size = model.output_shape[1]
      # Reshape to (batch, timesteps, features_per_timestep)
      timesteps = 16
      if _TIME_STEPS:
          # Flatten is row-major over (time, feature, channel), so splitting on
          # the conv map's time dimension keeps each step to one time position.
          timesteps = model.layers[-2].output.shape[1]
      features_per_timestep = flattened_size // timesteps
      model.add(Reshape((timesteps, features_per_timestep)))
      if _LSTM_NORM:
          # conv3's raw ReLU output is unbounded and saturated every LSTM gate
          model.add(tf.keras.layers.LayerNormalization())
      if _TIME_STEPS:
          model.add(Dense(64))  # per-step projection: 1024 -> 64
      print('3 (after reshape for LSTM)',model.output_shape)
    
      # LSTM layer with dropout for regularization
      model.add(LSTM(lstm_units, dropout=0.2))  # (batch, lstm_units)
      print('4 (after LSTM)',model.output_shape)
    
    # --- Head ---
    model.add(Dense(256, activation='relu', kernel_regularizer=regularizers.l2(0.0001)))
    model.add(Dropout(0.3))
    
    # 動態輸出層：根據實際 ticker 數量
    print('num_tickers_in_batch',num_tickers_in_batch)
    model.add(Dense(num_tickers_in_batch, activation='sigmoid'))


#     inp = layers.Input(shape=(None, *X_train.shape[2:]))

# # We will construct 3 `ConvLSTM2D` layers with batch normalization,
# # followed by a `Conv3D` layer for the spatiotemporal outputs.
#     x = layers.ConvLSTM2D(
#     filters=64,
#     kernel_size=(5, 5),
#     padding="same",
#     return_sequences=True,
#     activation="relu",
#     )(inp)



  X_fit, y_fit, X_val, y_val = (
      _chronological_validation_split(X_train, y_train) if epochs > 1
      else (X_train, y_train, None, None)
  )
  validation_data = (X_val, y_val) if X_val is not None else None
  monitor = 'val_loss' if validation_data is not None else 'loss'
  es = tf.keras.callbacks.EarlyStopping(
      monitor=monitor,
      patience=5,  # ⬇️ Reduced patience from 15 to 5 for faster stopping
      min_delta=1e-4,  # ✨ Only count improvement if loss decreases by 0.0001
      restore_best_weights=True,  # ✨ Restore weights from best epoch
      verbose=1
  )
  lr = tf.keras.callbacks.LearningRateScheduler(scheduler)

  # Compile checks
  # Compile checks
  # Use try-except to safely check for optimizer existence
  has_optimizer = False
  try:
      if model.optimizer is not None:
          has_optimizer = True
  except AttributeError:
      pass

  if not has_optimizer:
      loss=tf.keras.losses.BinaryCrossentropy()
      myopt=tf.keras.optimizers.Adam(learning_rate=learningRateFollowingIterations, clipnorm=_CLIPNORM)
      model.compile(loss=loss, optimizer=myopt, metrics=['mse'])
      print(model.summary())
  else:
      # Manually set learning rate for existing optimizer. No try/except: a
      # silent failure here leaves fine-tuning on Phase 1's last learning rate.
      model.optimizer.learning_rate.assign(learningRateFollowingIterations)

  print('shape',X_train.shape[1])
  print('x shape 2',X_train.shape[2])
  print('shape y',y_train.shape)
  print('X_train shape before fit:', X_train.shape)
  print('y_train shape before fit:', y_train.shape)
  
  # 確保 y_train 的形狀與模型輸出匹配
  if len(y_train.shape) == 1:
    y_train = y_train.reshape(-1, 1)  # (batch,) -> (batch, 1)
  if len(y_fit.shape) == 1:
    y_fit = y_fit.reshape(-1, 1)
  if y_val is not None and len(y_val.shape) == 1:
    y_val = y_val.reshape(-1, 1)
  if y_val is not None:
    validation_data = (X_val, y_val)
  
  # X_train 已經是正確的形狀 (batch, 40, features, num_tickers)，不需要 expand_dims
  fit_kwargs = {'validation_data': validation_data} if validation_data is not None else {}
  model.fit(X_fit, y_fit, epochs=epochs,batch_size=batch_size, callbacks=[es,lr], verbose=verbose, shuffle=False, **fit_kwargs)
  # print(model.summary()) # Reduce log noise
  return model

# dfObserve['atvi']

# dfObserve['atvi']['label']

def testTrainData(dfObserve, rawDf):
  df=dfObserve
  # NextDayClose is dropped from the model inputs: the label is
  # NextDayClose > close, so leaving it in puts the answer in the window.
  testData  = df.iloc[33:,0:noOfColumns].drop(columns=['NextDayClose'])
  # testData  = dfObserve.iloc[33:,0:]
  print(len(testData))
  #allLabels = dfObserve.loc[date(2010,8,16):,"NextDayClose"]

  # allLabels = df.loc[dfObserve.index.get_level_values(level = 'date') >= '08/16/2010', "NextDayClose"]
  # df = df[(df['date'] > '2010-08-16')]
  # Label = 1 if next day's close is above today's close, else 0 -- taken from
  # the raw (unscaled) prices. close and NextDayClose are standardized with
  # separate mean/std, so their scaled difference can have the wrong sign.
  df['label'] = (rawDf['NextDayClose'] - rawDf['close'] > 0).astype(int).values
  allLabels = df['label']
  print('en',allLabels)
  # pL = 1
  # end = daysOfInterest[pL] - timedelta(days=1)
  # start = end - timedelta(days=100)
  # dateRange = (testData.loc[start:end])
  # labelRange = (allLabels.loc[start:end])

  testData.reset_index(inplace=True)
  
  # Recalculate label on the sliced testData to ensure alignment
  # Note: testData now has 'close' and 'NextDayClose'? 
  # Wait, testData might not have NextDayClose if noOfColumns < len.
  # But df (original) has it.
  
  # Better: Slice allLabels from df to match testData's range (33:)
  allLabels = df['label'].iloc[33:]
  
  # Reset index of allLabels to match testData's 0..N index
  allLabels = allLabels.reset_index(drop=True)
  
  print(f"DEBUG: allLabels shape={allLabels.shape}, unique={allLabels.unique()}")

  slices = [testData,allLabels]
  return slices

# dfObserve[ticker]['label'] = (dfObserve[ticker]['NextDayClose'] - dfObserve[ticker]['close'] > 0).astype(int)
# dfObserve['nflx']

scaledData={}
enc1={}
scaledDataFrame={}
testData={}
allLabels={}
dfNextDayClose={}
for ticker in tickers:
  dfNextDayClose[ticker] = dfObserve[ticker]["NextDayClose"]
  print('close',len(dfNextDayClose[ticker]))
for ticker in tickers:
  # 根據階段定義訓練資料的截止日期，避免資料洩漏
  train_end_date = phase1_cfg['train_cutoff']

  # 使用修正的 scalingFunc，避免資料洩漏
  scaledData[ticker] = scalingFunc(dfObserve[ticker], train_end_date)
  enc1[ticker] = scaledData[ticker][1]  # Only one encoder now (StandardScaler)
  scaledDataFrame[ticker] = scaledData[ticker][0]
  testData[ticker] = testTrainData(scaledDataFrame[ticker], dfObserve[ticker])[0]
  allLabels[ticker] = testTrainData(scaledDataFrame[ticker], dfObserve[ticker])[1]
  print(len(allLabels[ticker]))

gtLabelsAll={}
for ticker in tickers:
 gtLabelsAll[ticker] = scaledDataFrame[ticker].iloc[33:]['PrevDayTrend']

# def runAllNewDay(dfArray,X_test_list,Y_test_list,newDates):
#   completedDfs = []
#   completedOutputs = []
#   calculations = []
#   trueTrends = []

#   for i in range(len(dfArray)):
#     dfObserve = dfArray[i]
#     print(stocks[i])
#     print('beginning data prep ' + str(i))
#     dfNextDayClose = dfObserve["NextDayClose"]
#     scaledData = scalingFunc(dfObserve)
#     enc1 = scaledData[1]
#     enc2 = scaledData[2]
#     scaledDataFrame = scaledData[0]

#     ##new
#     nextDayNorm = scaledDataFrame['NextDayClose']

#     testData = testTrainData(scaledDataFrame)[0]
#     allLabels = testTrainData(scaledDataFrame)[1]
#     print('completed data prep ' + str(i) + '\nBeginning Model Training & Predictions')
#     outputDf = tpcNewXTest(dfNextDayClose,enc1,enc2,nextDayNorm,X_test_list,Y_test_list,newDates)
#     actualDf = outputDf[0]
#     print('completed model; attempting appends')
#     calculations.append(outputDf[1])
#     completedOutputs.append(outputDf)
#     # completedDfs.append(checkDates(actualDf,newDates))
#     completedDfs.append(checkDates(actualDf,newDates,stocks[i]))
#     trueTrends.append(dfObserve['NextDayTrend'])
#     print('completed loop ' + str(i))

#   finalOutput = [completedDfs,calculations,completedOutputs,trueTrends]
#   return finalOutput

def genNewXTest(days):
  X_test = []
  Y_test = []
  newTestDays = genRandTestDays(days)
  for i in range(len(newTestDays)):
    print(i)
    tempVal = getXtest(newTestDays[i],slicingFV)
    X_test.append(tempVal[0])
    Y_test.append(tempVal[1])
  return X_test,Y_test,newTestDays

def genNewXTestStatic(dates):
  X_test = []
  Y_test = []

  for i in range(len(dates)):
    print(i)
    tempVal = getXtest(dates[i],slicingFV)
    X_test.append(tempVal[0])
    Y_test.append(tempVal[1])
  return X_test,Y_test,dates

# RUNNER: CHANGE HERE NUMBER OF DAYS SUBJECT TO EXPERIMENTAL EVALUATION

# from datetime import datetime

##Generate new test dates
# newDates = genNewXTest(numDaysToTest)
# newDates

##Run with static dates & data
# staticDates = genNewXTestStatic(testDates)
# newDates = staticDates



# ============================================
# PHASE 1: 初始訓練（按 trend 決定截斷日期）
# ============================================

print("\n" + "="*80)
print("PHASE 1: INITIAL PRE-TRAINING")
print("="*80)

# phase1_config / phase1_cfg are defined once near the top of the script
# (env-derived window config), consumed here and by every other date-window
# site.
phase1_models = {}

def _joint_training_data(day, startingDay=False, **kw):
    # Stack the group's tickers as channels. Every ticker's windows end on the
    # same dates, so the shorter histories are aligned on the most recent rows.
    parts = [trainingData([day], slicingFV, t, startingDay, **kw) for t in tickers]
    if any(d is None or len(d[0]) == 0 for d in parts):
        return None, None
    if _POOL:
        # Stack the tickers' samples instead: one single-channel model for the
        # whole group, sample count = sum over tickers. Samples are ordered by
        # window end date (tickers interleaved) because fit() runs unshuffled.
        order = np.argsort(np.concatenate([np.arange(-len(d[0]), 0) for d in parts]), kind='stable')
        X = np.concatenate([d[0] for d in parts])[order][..., np.newaxis]   # (sum n, 40, features, 1)
        y = np.concatenate([d[2] for d in parts])[order]                    # (sum n,)
        return X, y
    n = min(len(d[0]) for d in parts)
    X = np.stack([d[0][-n:] for d in parts], axis=3)   # (n, 40, features, tickers)
    y = np.stack([d[2][-n:] for d in parts], axis=1)   # (n, tickers)
    return X, y

print(f"Trend: {trend.upper()}")
print(f"Phase 1 training: {phase1_cfg['start']} ~ {phase1_cfg['end']}")
print(f"Phase 2 testing:  {phase1_cfg['test_start']} ~ {phase1_cfg['test_end']}")

if _JOINT:
    # tail alignment in _joint_training_data needs identical trading calendars
    _cal = [testData[t]['date'][testData[t]['date'] <= phase1_cfg['test_end']].tolist() for t in tickers]
    _n = min(len(c) for c in _cal)
    assert all(c[-_n:] == _cal[0][-_n:] for c in _cal), 'tickers in the group have different trading dates'
    print(f"Phase 1 BULK training, joint model for {tickers}")
    X_train, y_train = _joint_training_data(datetime.strptime(phase1_cfg['end'], '%Y-%m-%d').date())
    print(f"  Data shape: X={X_train.shape}, y={y_train.shape}")
    phase1_models['__group__'] = trainModel_CNN(X_train, y_train, epochsFirstIteration, batch_size=512)
    if _SAVE_VIZ:
        phase1_models['__group__'].save(_VIZ + f'{trend}_group_phase1.keras')
    del X_train, y_train

# 為每個 ticker 訓練 Phase 1 初始模型
for ticker_idx, ticker in enumerate([] if _JOINT else tickers):
    # ==============================================================================
    # ⚡ MODIFIED PHASE 1: BULK TRAINING (一次性訓練歷史資料)
    # ==============================================================================
    print(f"\n[{ticker_idx+1}/{len(tickers)}] {ticker}: Phase 1 BULK training")
    
    # 1. 獲取 Phase 1 結束日期 (作為訓練資料的截止點)
    phase1_end_date = datetime.strptime(phase1_cfg['end'], '%Y-%m-%d').date()
    
    # 2. 準備全量歷史訓練數據 (從資料起始點 ~ Phase 1 結束點)
    try:
        # passing startingDay=False (default) ensure sliceFrom=0
        print(f"  Generating bulk training data up to {phase1_end_date}...")
        tData = trainingData([phase1_end_date], slicingFV, ticker)
        
        if tData is None or len(tData[0]) == 0:
            print(f"  ❌ Error: No training data generated for {ticker} (Target: {phase1_end_date})")
            phase1_models[ticker] = None
            continue

        X_train = np.expand_dims(tData[0], axis=3)
        y_train = tData[2] # Corrected from tData[1] (which is classes/normalized trend)
        
        print(f"  Data shape: X={X_train.shape}, y={y_train.shape}")
        print(f"  Training model on {len(X_train)} historical samples...")

        # 3. Calculate Class Weights to handle imbalance
        from sklearn.utils import class_weight
        unique_classes = np.unique(y_train)
        class_weights_val = class_weight.compute_class_weight(
            class_weight='balanced',
            classes=unique_classes,
            y=y_train
        )
        class_weights_dict = dict(zip(unique_classes, class_weights_val))
        print(f"  Class Weights: {class_weights_dict}")

        # 3. 訓練模型 (一次性訓練)
        # 使用 epochsFirstIteration 進行充分訓練
        # 批量大小設為較大值 (例如 32 或 64) 以穩定梯度
        phase1_model = trainModel_CNN(
            X_train, 
            y_train, 
            epochsFirstIteration,
            batch_size=512,
            # class_weight=class_weights_dict  # Pass weights
        )
        
        phase1_models[ticker] = phase1_model
        if _SAVE_VIZ:
            # Saved now: Phase 2 keeps fitting this same model object.
            phase1_model.save(_VIZ + f'{trend}_{ticker}_phase1.keras')
        print(f"  ✅ Phase 1 BULK training complete for {ticker}")
        
    except Exception as e:
        print(f"  ❌ Phase 1 training failed for {ticker}: {e}")
        phase1_models[ticker] = None
        import traceback
        traceback.print_exc()

    # 清理記憶體
    if 'X_train' in locals(): del X_train
    if 'y_train' in locals(): del y_train
    if 'tData' in locals(): del tData
    gc.collect()

print("\n" + "="*80)
print("PHASE 2: TEST PERIOD WITH TRAIN/TEST SPLIT")
print("="*80 + "\n")

# ============================================
# PHASE 2：測試期間的資料切分與預測
# ============================================

# Phase 2 配置：使用 Phase 1 中定義的期間
start_date = phase1_cfg['test_start']
end_date = phase1_cfg['test_end']
train_end_date = phase1_cfg['train_cutoff']

print(f"Filtering Phase 2 test data: {start_date} ~ {end_date}")

for ticker in tickers:
  # 篩選測試期間的資料
  # Uptrend window is [test_start, SPLIT_DATE) -- exclusive end, matching
  # baseline.py's get_trend_data(); downtrend stays inclusive-inclusive.
  end_mask = (textPolarity[ticker]['Date'] < end_date) if trend == 'uptrend' \
        else (textPolarity[ticker]['Date'] <= end_date)
  textPolarity[ticker] = textPolarity[ticker][
    (textPolarity[ticker]['Date'] >= start_date) & end_mask
  ]

for ticker in tickers:
  # newDates = [datetime.strptime(date, '%m/%d/%Y').date() for date in textPolarity[ticker]['Date']]
  # newDates = [date.date() for date in filtered_df[ticker]['date']]
  newDates = [date.date() for date in textPolarity[ticker]['Date']]
  # newDates=newDates[0:10]
#  newDates
 # newDates=[*set(newDates)]
  print(ticker,len(newDates))
# newDates

# ##non func version part 1
# # dfNextDayClose = justOne[0]["NextDayClose"]
# # scaledData = scalingFunc(justOne[0])
# # enc1 = scaledData[1]
# # enc2 = scaledData[2]
# # scaledDataFrame = scaledData[0]

# # nextDayNorm = scaledDataFrame['NextDayClose']
# # nextDayNorm = scaledDataFrame['NextDayClose']

# # dfObserve.index

# # dfPrevDayClose = justOne["PrevDayClose"]
# # scaledData = scalingFunc(justOne)
# # enc1 = scaledData[1]
# # enc2 = scaledData[2]
# # scaledDataFrame = scaledData[0]

# #testData = testData.set_index(['date','symbol'],append=False)

# # print(testData.index)


# tempVal={}
# prevDayNorm={}
# X_test = {}
# Y_test = {}
# for ticker in tickers:

#  X_test[ticker] = []
#  Y_test[ticker] = []
#  for i in range(len(newDates)):
#    print(newDates[i])
#    tempVal[ticker] = getXtest(newDates[i],slicingFV)
#    print(ticker)

#    X_test[ticker].append(tempVal[ticker][0])
#    Y_test[ticker].append(tempVal[ticker][1])
#  if ticker=='aapl':
#     a=X_test[ticker]
#     d=Y_test[ticker]
#  if ticker=='tsla':
#     b=X_test[ticker]
#     e=Y_test[ticker]

#  if ticker=='amzn':
#     c=X_test[ticker]
#     f=Y_test[ticker]





#  prevDayNorm[ticker] = scaledDataFrame[ticker]['PrevDayClose']
#    #prevDayNorm = scaledDataFrame['PrevDayClose']



#  print(np.shape(X_test[ticker]))
#  print(np.shape(Y_test[ticker]))

# a = np.expand_dims(a, axis=3)
# b = np.expand_dims(b, axis=3)
# c  = np.expand_dims(c, axis=3)
# X_test = np.concatenate((a,b,c), axis=3)
# d = np.expand_dims(d, axis=1)
# e = np.expand_dims(e, axis=1)
# f = np.expand_dims(f, axis=1)
# Y_test = np.concatenate((d,e,f), axis=1)
# print(type(X_test))
# print(np.shape(X_test))
# print(np.shape(Y_test))



# # exchange the last two values
# X_test = np.transpose(X_test, (0, 1, 2, 4,3))
# Y_test = np.transpose(Y_test, (0,2,1))
# # the new shape of X_test will be (10, 20, 40, 30)

# print(np.shape(X_test))
# print(np.shape(Y_test))
# # testData = testTrainData(scaledDataFrame)[0]
# # allLabels = testTrainData(scaledDataFrame)[1]

import numpy as np

def getXtest(testDay, slicingFactor, ticker):
  """Return X_test window(s) and closing-only Y for a specific ticker and date."""
  X_test = []
  Y_test_closing_only = []

  testDay_str = datetime.strftime(testDay, '%Y-%m-%d')
  idx = testData[ticker][testData[ticker]['date'] == testDay_str].index
  if len(idx) == 0:
    print(f"No data found for {ticker} on {testDay_str}")
    return np.array([]), []
  testDay_index = idx[0]

  tempDf = testData[ticker].copy()
  cols_to_drop = ['date', 'symbol']
  if 'splits' in tempDf.columns:
    cols_to_drop.append('splits')
  if 'dividends' in tempDf.columns:
    cols_to_drop.append('dividends')
  tempDf = tempDf.drop(cols_to_drop, axis=1).reset_index(drop=True)

  # Window = the slicingFactor rows ending ON the test day (its close is known
  # when predicting the next day's direction). This matches trainingData(),
  # where each window's label belongs to the window's last row.
  start_index = max(0, testDay_index - slicingFactor + 1)
  for i in range(start_index, testDay_index + 1):
    if i + slicingFactor <= len(tempDf):
      X_test.append(tempDf.iloc[i:i + slicingFactor].values)
      Y_test_closing_only.append(tempDf['close'].iloc[i])

  X_test = np.array([X_test[0]]) if len(X_test) > 0 else np.array([])

  return X_test, Y_test_closing_only

def prepare_data(tickers, newDates, slicingFV, scaledDataFrame):
  """Build per-ticker test sets and align lengths before concatenation."""
  X_test_per_ticker, Y_test_per_ticker, prevDayNorm = {}, {}, {}

  for ticker in tickers:
    X_test_per_ticker[ticker], Y_test_per_ticker[ticker] = [], []
    prevDayNorm[ticker] = scaledDataFrame[ticker]['PrevDayClose']

  for d in newDates:
    print(d)
    for ticker in tickers:
      Xt, Yt = getXtest(d, slicingFV, ticker)
      X_test_per_ticker[ticker].append(Xt)
      Y_test_per_ticker[ticker].append(Yt)
      print(ticker)
      print(np.shape(X_test_per_ticker[ticker]))
      print(np.shape(Y_test_per_ticker[ticker]))

  # Convert and expand dims with explicit float32 to save memory
  for ticker in tickers:
    X_test_per_ticker[ticker] = np.array(X_test_per_ticker[ticker], dtype=np.float32)
    Y_test_per_ticker[ticker] = np.array(Y_test_per_ticker[ticker], dtype=np.float32)

  # Align by min length across tickers (along batch/date axis)
  min_len = min(X_test_per_ticker[t].shape[0] for t in tickers if X_test_per_ticker[t].size > 0)
  X_list = []
  Y_list = []
  for t in tickers:
    Xt = X_test_per_ticker[t][-min_len:] if X_test_per_ticker[t].size > 0 else np.array([], dtype=np.float32)
    Yt = Y_test_per_ticker[t][-min_len:] if Y_test_per_ticker[t].size > 0 else np.array([], dtype=np.float32)
    if Xt.size == 0 or Yt.size == 0:
      # If any ticker has no data, skip alignment entirely
      continue
    # Xt shape should be (min_len, 1, 40, 18) -> squeeze to (min_len, 40, 18)
    if len(Xt.shape) == 4:
      Xt = Xt.squeeze(axis=1)  # Remove the extra dimension from getXtest
    X_list.append(Xt)
    Y_list.append(Yt)

  if not X_list or not Y_list:
    print("prepare_data: No aligned data to concatenate")
    return np.array([], dtype=np.float32), np.array([], dtype=np.float32), prevDayNorm

  # Clear intermediate variables before stacking
  del X_test_per_ticker, Y_test_per_ticker
  gc.collect()
  
  # Stack along last axis to get (min_len, 40, 18, num_tickers)
  # Use float32 to reduce memory by half compared to float64
  combined_X_test = np.stack(X_list, axis=-1).astype(np.float32)
  combined_Y_test = np.stack(Y_list, axis=-1).astype(np.float32)

  print(type(combined_X_test), np.shape(combined_X_test), np.shape(combined_Y_test))

  return combined_X_test, combined_Y_test, prevDayNorm


# Assuming tickers, newDates, slicingFV, and scaledDataFrame are defined elsewhere
# X_test, Y_test, prevDayNorm = prepare_data(tickers, newDates, slicingFV, scaledDataFrame)


# Clean up memory before allocating large arrays
print("Cleaning up memory before prepare_data...")
gc.collect()

X_test, Y_test, prevDayNorm = prepare_data(tickers, newDates, slicingFV, scaledDataFrame)


len(newDates)

import psutil

# --- CNN2D_SAVE_VIZ helpers -------------------------------------------------
_viz_probe, _viz_h, _viz_p = {}, {}, {}

def _viz_record(ticker, day_idx, model, x, pred_value):
    # Per test day: the LSTM output for that day's window, from the model as it
    # was when it made the prediction; plus a model snapshot every 30 days.
    if ticker not in _viz_probe or _viz_probe[ticker][0] is not model:
        _lstm = [l for l in model.layers if l.__class__.__name__ == 'LSTM']
        # without the LSTM (ablation) record the first dense layer of the head instead
        lstm_layer = _lstm[0] if _lstm else [l for l in model.layers if l.__class__.__name__ == 'Dense'][0]
        _viz_probe[ticker] = (model, tf.keras.Model(model.inputs, lstm_layer.output))
    h = np.asarray(_viz_probe[ticker][1](x, training=False))[0]
    _viz_h.setdefault(ticker, []).append(h)
    _viz_p.setdefault(ticker, []).append(pred_value)
    if day_idx % 30 == 0 or day_idx == len(newDates) - 1:
        model.save(_VIZ + f'{trend}_{ticker}_day{day_idx:03d}.keras')

def _viz_dump():
    for idx, ticker in enumerate(tickers):
        np.savez(_VIZ + f'{trend}_{ticker}_data.npz',
                 X_test=X_test[:, :, :, idx],
                 dates=np.array([str(d) for d in newDates]),
                 features=np.array([c for c in testData[ticker].columns if c not in ('date', 'symbol')]),
                 lstm_h=np.array(_viz_h.get(ticker, _viz_h.get('group', []))),
                 preds=np.array(_viz_p.get(ticker, _viz_p.get('group', []))))

def tpcNewXTest(NextDayInfo, enc1, nextDayNorm, X_test, Y_test, newDates, forecastingFlag):
    """
    修正版本：避免資料洩漏的模型訓練與預測流程
    注意：現在只使用一個 encoder (StandardScaler)
    """
    predictions2 = []
    predictionsProbCNN = []
    predictionsNormCNN = []

    print('Beginning tpc')

    NextDayInfoNorm = []
    actual = []

    # 收集實際值和標準化值
    for i in range(len(newDates)):
        for ticker in tickers:
            x = newDates[i]
            date_str = datetime.strftime(x, '%Y-%m-%d')
            try:
                actual_val = dfObserve[ticker].loc[dfObserve[ticker].index.get_level_values('date') == date_str]['close']
                actual.append(actual_val.iloc[0] if len(actual_val) > 0 else 0)
                
                norm_val = nextDayNorm[ticker].loc[date_str]
                NextDayInfoNorm.append(norm_val.iloc[0] if hasattr(norm_val, 'iloc') else norm_val)
            except (KeyError, IndexError) as e:
                print(f"Error accessing data for {ticker} on {date_str}: {e}")
                actual.append(0)
                NextDayInfoNorm.append(0)

    NextDayInfoNorm = np.array(NextDayInfoNorm).reshape(len(newDates), len(tickers))
    actual = np.array(actual).reshape(len(newDates), len(tickers))

    # Clear session at start
    tf.keras.backend.clear_session()
    
    # Get the process ID (PID) for memory monitoring
    pid = os.getpid()
    before_memory = psutil.Process(pid).memory_info().rss
    base_batch_size = 64 # Optimized fixed batch size
    
    # 為每個日期訓練和預測（每個 ticker 獨立處理）
    models_dict = {}  # 存儲每個 ticker 的模型
    
    for i in range(len(newDates)):
        days_left = len(newDates) - (i + 1)
        progress_pct = ((i + 1) / len(newDates)) * 100
        print(f"\n{'='*80}")
        print(f"Processing date {i+1}/{len(newDates)} ({progress_pct:.1f}%) | Remaining: {days_left} days")
        print(f"Current Date: {newDates[i]}")
        print(f"{'='*80}")
        
        date_predictions = []  # 當天所有 ticker 的預測
        
        if _JOINT:
            if i == 0:
                X_train, y_train = _joint_training_data(newDates[i], rolling=True)
            else:
                X_train, y_train = _joint_training_data(newDates[i], newDates[i-1], rolling=True,
                                                        anchorDay=newDates[0] if _EXPANDING else None)
            print(f"Training data for group: X={X_train.shape}, y={y_train.shape}")
            model = trainModel_CNN2(X_train, y_train, epochsFollowingIterations,
                                    models_dict.get('__group__', phase1_models['__group__']),
                                    batch_size=base_batch_size)
            models_dict['__group__'] = model
            if _POOL:
                x_day = np.moveaxis(X_test[i], -1, 0)[..., np.newaxis]   # (tickers, 40, features, 1)
                pred = model.predict(x_day, verbose=0)[:, 0]
                x_day = x_day[:1]
            else:
                x_day = X_test[i][np.newaxis]          # (1, 40, features, tickers)
                pred = model.predict(x_day, verbose=0)[0]
            for t, pv in zip(tickers, pred):
                print(f"Prediction for {t}: {float(pv):.4f}")
                date_predictions.append(float(pv))
            if _SAVE_VIZ:
                _viz_record('group', i, model, x_day, [float(v) for v in pred])
            del X_train, y_train
            gc.collect()

        # 為每個 ticker 獨立訓練和預測
        for ticker_idx, ticker in enumerate([] if _JOINT else tickers):
            print(f"\n--- Processing ticker {ticker} ({ticker_idx+1}/{len(tickers)}) ---")
            
            # 準備當前 ticker 的訓練資料
            if i == 0:
                tData = trainingData([newDates[i]], slicingFV, ticker, rolling=True)
            else:
                tData = trainingData([newDates[i]], slicingFV, ticker, newDates[i-1], rolling=True,
                                     anchorDay=newDates[0] if _EXPANDING else None)
            
            no_training_data = tData is None or len(tData[0]) == 0
            if no_training_data:
                print(f"Warning: No training data for {ticker} on {newDates[i]}, skipping training for this step")
                # Can't build a training batch from empty data -- reuse the
                # most recent model for prediction only (skip the
                # training-data-prep / fit block below entirely).
                if ticker in models_dict:
                     model = models_dict[ticker] # Use previous model
                elif ticker in phase1_models and phase1_models[ticker] is not None:
                     model = phase1_models[ticker]
                else:
                     print("No model available for prediction.")
                     date_predictions.append(0.5)
                     continue

            if not no_training_data:
                # 準備訓練資料 (單個 ticker)
                X_train = np.expand_dims(tData[0], axis=3)  # (samples, timesteps, features, 1)
                y_train = tData[2]  # (samples,) - Corrected from tData[1] (classes)

                print(f"Training data for {ticker}: X={X_train.shape}, y={y_train.shape}")

                # 動態批次大小 - FIXED to optimal value
                current_batch_size = base_batch_size

                # 模型訓練：為每個 ticker 使用獨立的模型
                if i == 0:
                    # 第一天：使用 Phase 1 預訓練的模型（如果有）
                    if ticker in phase1_models and phase1_models[ticker] is not None:
                        print(f"Using Phase 1 pre-trained model for {ticker}")
                        model = trainModel_CNN2(X_train, y_train, epochsFollowingIterations,
                                              phase1_models[ticker], batch_size=current_batch_size)
                    else:
                        print(f"Training new initial model for {ticker}")
                        model = trainModel_CNN(X_train, y_train, epochsFirstIteration,
                                             batch_size=current_batch_size)
                    models_dict[ticker] = model
                else:
                    # 後續日期：使用前一天訓練好的模型繼續訓練
                    if ticker in models_dict:
                        print(f"Fine-tuning model for {ticker}, day: {i}, batch_size: {current_batch_size}")
                        model = trainModel_CNN2(X_train, y_train, epochsFollowingIterations,
                                              models_dict[ticker], batch_size=current_batch_size)
                        models_dict[ticker] = model
                    else:
                        print(f"Warning: No existing model for {ticker}, training new one")
                        model = trainModel_CNN(X_train, y_train, epochsFirstIteration,
                                             batch_size=current_batch_size)
                        models_dict[ticker] = model

            # 進行預測（使用當前 ticker 的測試數據）
            try:
                if i < len(X_test):
                    # X_test shape: (samples, time, features, tickers)
                    # Correctly slice: [sample_idx, :, :, ticker_idx]
                    X_test_ticker = X_test[i, :, :, ticker_idx]
                    
                    # Reshape to (1, 40, 18, 1) for prediction
                    X_test_ticker = X_test_ticker[np.newaxis, :, :, np.newaxis]
                    
                    pred = model.predict(X_test_ticker, verbose=0)
                    pred_value = float(pred[0][0]) if pred.shape[-1] == 1 else float(pred[0])
                    print(f"Prediction for {ticker}: {pred_value:.4f}")
                    date_predictions.append(pred_value)
                    if _SAVE_VIZ:
                        try:
                            _viz_record(ticker, i, model, X_test_ticker, pred_value)
                        except Exception as e:
                            print(f"VIZ record error for {ticker} on day {i}: {e}")
                else:
                    print(f"Warning: No test data for {ticker} on {newDates[i]}")
                    date_predictions.append(0.5)
            except Exception as e:
                print(f"Prediction error for {ticker} on day {i}: {e}")
                date_predictions.append(0.5)
            
            # 清理記憶體
            if not no_training_data:
                del X_train, y_train
            del tData
            gc.collect()
        
        # 記憶體監控
        after_memory = psutil.Process(pid).memory_info().rss
        memory_diff = after_memory - before_memory
        print(f"\nMemory - before: {before_memory/1e9:.2f}GB, after: {after_memory/1e9:.2f}GB, diff: {memory_diff/1e9:.2f}GB")
        
        # 儲存當天所有 ticker 的預測
        for pred_value in date_predictions:
            predictions2.append(pred_value)
            predictionsNormCNN.append(pred_value)
            predictionsProbCNN.append(pred_value)

    print('Predictions Complete')

    # 轉換為正確的陣列格式
    predictions2 = np.array(predictions2)
    predictionsNormCNN = np.array(predictionsNormCNN)
    predictionsProbCNN = np.array(predictionsProbCNN)

    print(f"Final predictions shape: {predictions2.shape}")
    print(f"Final actual shape: {actual.shape}")
    print(f"Final NextDayInfoNorm shape: {NextDayInfoNorm.shape}")

    return predictions2, predictionsNormCNN, predictionsProbCNN, NextDayInfoNorm, actual

# Adjust the function arguments and implementation as needed based on the context of your code.

tickers

len(newDates)

# import tracemalloc
# import psutil
# def tpcNewXTest(NextDayInfo,enc1,enc2,nextDayNorm,X_test,Y_test,newDates,forecastingFlag):
#   predictions = []
#   predictions2=[]
#   predictionsProbLSTM = []
#   predictionsNorm = []
#   actual = []
#   actualDenorm = []
#   arimaPreds  = []
#   deNormArimaPreds  = []
#   NextDayInfoNorm = []
#   GBTpredictions = []
#   predictionsProbCNN=[]
#   predictionsNormCNN=[]

#   print('Beginning tpc')
#   tracemalloc.start()
#   # Original
#   # tData = trainingData(daysOfInterest,5)

#   # Original
#   # print('Beginning Model Training')

#   # model = trainModel(tData[0],tData[1])
#   NextDayInfoNorm=[]
#   actual=[]
#   for i in range(len(newDates)):
#     for ticker in tickers:

#       x = newDates[i]
#       dateL = [int(x.strftime('%Y')),int(x.strftime('%m')),int(x.strftime('%d'))]
#       print('appending actual values')
#       actual.append(dfObserve[ticker].loc[dfObserve[ticker].index.get_level_values('date') == datetime.strftime(newDates[i],'%Y-%m-%d')]['close'])
#       print(actual)
#       #NextDayInfoNorm.append(nextDayNorm.loc[date(dateL[0],dateL[1],dateL[2])][0])
#       print('appending next day')
#       a=nextDayNorm[ticker].loc[datetime.strftime(date(dateL[0],dateL[1],dateL[2]),'%Y-%m-%d')][0]
#       NextDayInfoNorm.append((a))
#   print(NextDayInfoNorm)
#   print(len(actual))
#   NextDayInfoNorm = np.array(NextDayInfoNorm).reshape(len(newDates), len(tickers))
#   actual= np.array(actual).reshape(len(newDates), len(tickers))
#   print(NextDayInfoNorm)
#   print(NextDayInfoNorm.shape)
#   print(actual.shape)

#   snapshot = tracemalloc.take_snapshot()
#   top_stats = snapshot.statistics('lineno')

#   print("[ Top 10 ]")
#   for stat in top_stats[:10]:
#       print(stat)

#   # print(NextDayInfoNorm.shape)
#   # NextDayInfoNorm= NextDayInfoNorm.reshape(4, 3)
#   # print('after',NextDayInfoNorm.shape)


#   # print("Models' Training Complete \nBeginning Predictions")
#   for i in range(len(newDates)):
#     for ticker in tickers:
#      # for i in range(50):
#      print(i)
#      print(newDates[i])
#      x = newDates[i]

#   snapshot = tracemalloc.take_snapshot()
#   top_stats = snapshot.statistics('lineno')

#   print("[ Top 10 ]")
#   for stat in top_stats[:10]:
#       print(stat)

#     #  if ticker=='aapl':
#     #     if i==0:
#     #       tData = trainingData([newDates[i]],slicingFV)
#     #       print('shape of X_train',tData[0].shape)
#     #     else:
#     #       startingPoint = newDates[i-1]
#     #       tData = trainingData([newDates[i]],slicingFV,startingPoint)
#     #       print('shape of X_train',tData[0].shape)
#     #       closingPrices = tData[2]
#     #  if ticker=='tsla':
#     #     if i==0:
#     #       tDataa = trainingData([newDates[i]],slicingFV)
#     #       print('shape of X_trainn',tDataa[0].shape)
#     #     else:
#     #       startingPoint = newDates[i-1]
#     #       tDataa = trainingData([newDates[i]],slicingFV,startingPoint)
#     #       print('shape of X_trainn',tDataa[0].shape)
#     #       closingPricess = tDataa[2]
#     #  if ticker=='amzn':
#     #   if i==0:
#     #     tDataaa= trainingData([newDates[i]],slicingFV)
#     #     print('shape of X_trainnn',tDataaa[0].shape)
#     #   else:
#     #     startingPoint = newDates[i-1]
#     #     tDataaa = trainingData([newDates[i]],slicingFV,startingPoint)
#     #     print('shape of X_trainnn',tDataa[0].shape)
#     #     closingPricesss = tDataaa[2]

#     # a = np.expand_dims(tData[0], axis=3)
#     # b = np.expand_dims(tDataa[0], axis=3)
#     # c  = np.expand_dims(tDataaa[0], axis=3)
#     # X = np.concatenate((a,b,c), axis=3)
#     # d = np.expand_dims(tData[1], axis=1)
#     # e = np.expand_dims(tDataa[1], axis=1)
#     # f = np.expand_dims(tDataaa[1], axis=1)
#     # X = np.concatenate((a,b,c), axis=3)
#     # y = np.concatenate((d,e,f), axis=1)
#     # print('shape of y', y.shape)




#     # # tickers = ['aapl', 'tsla', 'amzn']
#     # data = []

#     # training_funcs = {
#     #     'aapl': trainingData,
#     #     'tsla': trainingData,
#     #     'amzn': trainingData

#     # }

#     # for ticker in tickers:
#     #     tData = training_funcs[ticker]([newDates[i]], slicingFV) if i == 0 else training_funcs[ticker]([newDates[i]], slicingFV, newDates[i-1])
#     #     print(f'shape of X_train ({ticker}):', tData[0].shape)
#     #     closingPrices = tData[2]
#     #     data.append(tData)

#     # X_list = [np.expand_dims(tData[0], axis=3) for tData in data]
#     # y_list = [np.expand_dims(tData[1], axis=1) for tData in data]

#     # X = np.concatenate(X_list, axis=3)
#     # y = np.concatenate(y_list, axis=1)

#   data = []
#   training_funcs = {}
#   for ticker in tickers:
#       training_funcs[ticker] = trainingData

#   snapshot = tracemalloc.take_snapshot()
#   top_stats = snapshot.statistics('lineno')

#   print("[ Top 10 ]")
#   for stat in top_stats[:10]:
#       print(stat)



#   # Get the process ID (PID) of your Python process
#   pid = os.getpid()

#   # Get the memory usage before running the loop
#   before_memory = psutil.Process(pid).memory_info().rss

#   for i in range(len(newDates)):
#       tData_list = []
#       for ticker in tickers:
#           tData = training_funcs[ticker]([newDates[i]], slicingFV) if i == 0 else training_funcs[ticker]([newDates[i]], slicingFV, newDates[i-1])
#           print(f'shape of X_train ({ticker}):', tData[0].shape)
#           closingPrices = tData[2]
#           tData_list.append(tData)

#       X_list = [np.expand_dims(tData[0], axis=3) for tData in tData_list]
#       y_list = [np.expand_dims(tData[1], axis=1) for tData in tData_list]

#       X = np.concatenate(X_list, axis=3)
#       y = np.concatenate(y_list, axis=1)

#       # snapshot = tracemalloc.take_snapshot()
#       # top_stats = snapshot.statistics('lineno')

#       # print("[ Top 10 ]")
#       # for stat in top_stats[:10]:
#       #     print(stat)


#       print('shape of conca',X.shape)
#       print('Sanity check: y_train being fed to LSTM for prediction')
#       print('y_train',tData[1])

#       print(np.shape(tData[0]))
#       print(np.shape(tData[1]))
#       print(np.shape(tData[2]))
#       print(np.shape(tData[3]))
#       del tData, tData_list, X_list, y_list
#       print('last',i)


#       print('CNN training')

#       print(np.shape(X_test))
#       print(np.shape(Y_test))

#       if (i==0):
#         # model = trainModel_CNN(tData[0],tData[1],epochsFirstIteration)
#         model = trainModel_CNN(X, y, epochsFirstIteration)
#       else:
#         # model = trainModel_CNN(tData[0],tData[1],epochsFollowingIterations, model)
#         model = trainModel_CNN(X, y, epochsFollowingIterations, model)
#         print('Date left', len(newDates)-i)
#       print('cnn complete')



#       test_Predict_CNN = model.predict(X_test[i])
#       del X, y

#       # Get the memory usage after running the loop
#       after_memory = psutil.Process(pid).memory_info().rss

#       # Calculate the memory difference
#       memory_diff = after_memory - before_memory
#       print(f"before difference: {before_memory} bytes")
#       print(f"after difference: {after_memory} bytes")
#       print(f"Memory difference: {memory_diff} bytes")

#       # print('TEST PREDICT CNN')
#       print(test_Predict_CNN)
#       print(type(test_Predict_CNN))
#       print(test_Predict_CNN.shape)



#         ##undo normalization & append



#       if (forecastingFlag==True):
#         print('Day Appending')
#         denorm_step_1 = enc2.inverse_transform(test_Predict_CNN)
#         print('denorm',denorm_step_1)
#         denorm_step_2 = enc1.inverse_transform(denorm_step_1)
#         predictionsNormCNN.append(test_Predict_CNN[0][0])
#         predictions2.append(denorm_step_2[0][0])
#         print('pred',predictions2)
#       else:
#         print('Day Appending')
#         print('test',test_Predict_CNN)
#         predictionsNormCNN.append(test_Predict_CNN)
#         predictions2.append(test_Predict_CNN) # Wrong but maybe unused in classification
#         predictionsProbCNN.append(test_Predict_CNN)

#   print('Predictions Complete')

#   print(len(actual))

#   # index = tData[2].index))
#   # print(predArima)
#     # actualDenorm.append()
#   print(len(newDates))
#   print(actual)
#   print('Lenths')
#   print(type(actual))
#   print(actual.shape)
#   print(len(actual))
#   print(NextDayInfoNorm)
#   print(len(NextDayInfoNorm))
#   print(len(predictionsNormCNN))
#   print('shape of test',len(predictions2))
#   print(len(predictionsProbCNN))
#   print('predictions cnn',predictions2)
#   print(type(predictions2))

#   predictions2=np.array(predictions2)
#   predictions2=predictions2.flatten()
#   predictionsNormCNN=np.array(predictionsNormCNN)
#   predictionsNormCNN=predictionsNormCNN.flatten()
#   predictionsProbCNN=np.array(predictionsProbCNN)
#   predictionsProbCNN=predictionsProbCNN.flatten()
#   print('predictions cnn',predictions2)
#   print('predictions cnn2',predictionsNormCNN)
#   print('predictions cnn3',predictionsProbCNN)
#   print(type(predictions2))

#   for num_col in range(len(tickers)):
#     ticker = tickers[num_col]
#     print(ticker)
#     outputDf = pd.DataFrame(index=newDates)
#     print(len(outputDf.index))
#     outputDf['predicted_CNN'] = np.nan
#     outputDf['predictedNormCNN']=np.nan
#     outputDf['predictionsProbCNN']=np.nan
#     outputDf['actual'] = actual[:,num_col]
#     # print(actual[:,num_col])
#     for i in range(len(newDates)):
#      outputDf['predicted_CNN'].iloc[i] = predictions2[i]
#      outputDf['predictedNormCNN'].iloc[i] = predictionsNormCNN[i]
#      outputDf['predictionsProbCNN'].iloc[i] = predictionsProbCNN[i]
#     outputDf['NextDayInfoNorm'] = NextDayInfoNorm[:, num_col]

#     actual1=actual[:,num_col]
#     predictions=predictions2[num_col]
#     NextDayInfoNorm1=NextDayInfoNorm[:,num_col]
#     # calculationsDenormCNN = runCalculations(actual1,predictions)
#     # calculationsNormCNN = runCalculations(NextDayInfoNorm1,predictionsNormCNN)
#     # calculations = [calculationsDenormCNN,calculationsNormCNN]
#     #Adding code
#     trueTrends = dfObserve[ticker]['PrevDayTrend']
#     trends = dfObserve[ticker]['PrevDayTrend']
#     tn = textPolarity[ticker].copy()
#     print('tntextPolarity----------------------------------------------------------------------------------------------------', tn)
#     tn = tn.set_index('Date')
#     print('tntextPolarityindex----------------------------------------------------------------------------------------------------', tn)
#     # tn=tn.drop_duplicates()
#     print('tntextPolaritydropduplicated----------------------------------------------------------------------------------------------------', tn)
#     #tn=[*set(tn)]
#     print('tn.columns--------------------------------------------------------------------------------------------', tn.columns)
#     print('tn.index--------------------------------------------------------------------------------------------', tn.index)
#     print('2')
#     print(outputDf)

#     outputDf['Date'] = newDates

#     outputDf['Date'] = outputDf['Date'].map(lambda x: datetime.strftime(x, '%Y-%m-%d'))
#     outputDf['Date'] = pd.to_datetime(outputDf['Date'])
#     outputDf= outputDf.set_index("Date")
#     print(outputDf.head())
#     print('head--------------------------------------------------------------------------------------------',tn.head())
#     tn=tn[0:len(newDates)+1]
#     print('outputDf--------------------------------------------', outputDf)
#     print('tn--------------------------------------------', tn)
#     tn = pd.concat((tn, outputDf), axis='columns')
#     tn.head(len(newDates))
#     print('shape',np.shape(tn))
#     #prep for stacked code
#     tnI = tn.index
#     print('tnItnItnItnItnItnItnItnItnI', tnI)
#      #1 if predicted is higher, 0 is predicted is lower
#     print('tn',tn)
#     cnnDiff=[]
#     bertScore = [] #1 if positive / neutral, 0 if negative
#     trueTrend = []

#     predictionsProbCNN = []

#     actualEntriesTNI = []

#     polarityArr = []
#     polarityScores = []
#     posOrNeg = []

#     # for i in range(len(tn)):
#       # tempVar = tn.loc[tnI[i]]

#     print(tn.iloc[0])
#     print('testDF')
#     print(testDf)


#     for i in range(len(tn)):

#       tempVar = tn.iloc[i] # Here we are not asssessing the model as correct or wrong, but just noting if it predicted an up or downtrend

#       print('tempvar------------------------------------------------------------------------',tempVar)

#       tn['Date'] = tn.index



#       # tempPrevDay = datetime.strptime(tn.iloc[i]['Date'], '%Y-%m-%d') - timedelta(days=1)
#       tempPrevDay = datetime.strptime(str(tn.iloc[2]['Date']), '%Y-%m-%d %H:%M:%S') - timedelta(days=1)


#       print('DATE',tempPrevDay)


#       while(is_business_day(tempPrevDay) == False):
#         tempPrevDay= tempPrevDay-timedelta(days=1)
#         print(tempPrevDay)


#       tempPrevDay = tempPrevDay.strftime("%Y-%m-%d")
#       print("Prev day ", str(tempPrevDay))

#       try:
#         prevDayInfo = testDf[ticker].loc[tempPrevDay]
#         print('ppppp')
#         print(prevDayInfo)
#         print('a------------------------------------------------------------------------',prevDayInfo['close'])
#         print('b------------------------------------------------------------------------',tempVar['predicted_CNN'])
#         print('c------------------------------------------------------------------------',tempVar['Polarity'])

#         if(forecastingFlag==True):
#           if(prevDayInfo['close']<tempVar['predicted_CNN']): #actual is actually NextDayInfo
#             cnnDiff.append(1) # LSTM is predicting an uptrend :
#           else:
#             cnnDiff.append(0) # LSTM is predicting a downtrend
#         else:
#           # print(tempVar['predicted'])
#           cnnDiff.append(tempVar['predicted_CNN'])
#         print('cnn done')

#         predictionsProbCNN.append(tempVar['predictionsProbCNN'])
#         print(predictionsProbCNN)


#         if(tempVar['PosOrNeg'] == 'Positive'):
#           posOrNeg.append(1)
#         elif(tempVar['PosOrNeg'] == 'Negative'):
#           posOrNeg.append(0)

#         print(tn.index[i])
#         print('error3333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333')
#         #currentDay = testDf.loc[tn.index[i],ticker]
#         # print(testDf[ticker].loc[tn.iloc[i]['Date']])
#         # print(tn.iloc[i]['Date'])
#         # currentDay = testDf[ticker].loc[datetime.strptime(tn.iloc[i]['Date'], '%Y-%m-%d').strftime("%Y-%m-%d")]
#         currentDay = testDf[ticker].loc[tn.iloc[i]['Date']]
#         # print(testDf[ticker].loc[datetime.strptime(tn.iloc[i]['Date'], '%Y-%m-%d').strftime("%Y-%m-%d")])
#         print("currentDay trend:------------------------------------------------------------------- ", str(currentDay['PrevDayTrend']))

#         trueTrend.append(int(currentDay['PrevDayTrend']))
#         print('error444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444444')

#         # for thresh in range(0,1,0.01):
#         if(tempVar['Polarity']>text_threshold): #actual is actually NextDayInfo
#           polarityArr.append(1)
#         else:
#           polarityArr.append(0)
#         polarityScores.append(tempVar['Polarity'])

#         actualEntriesTNI.append(tnI[i])
#         print(actualEntriesTNI, tnI, 'actualEntriesTNI, tnIactualEntriesTNI, tnIactualEntriesTNI, tnIactualEntriesTNI, tnIactualEntriesTNI, tnIactualEntriesTNI, tnI')
#       except:
#         print("Date not found")
#         continue
#     print(polarityArr, 'polarityArrpolarityArrpolarityArrpolarityArrpolarityArrpolarityArrpolarityArrpolarityArrpolarityArrpolarityArrpolarityArrpolarityArrpolarityArrpolarityArr')



#     print('actua',len(actualEntriesTNI))
#     print('tni',len(tnI))
#     print('cnn len',len(cnnDiff))
#     print('pos',len(posOrNeg))
#     print('arr',len(polarityArr))
#     print('tyr',len(trueTrend))

#     print('3')
#     print(cnnDiff)


#     stackingTraining = pd.DataFrame(index=actualEntriesTNI)

#     stackingTraining['cnnDiff'] = cnnDiff
#     #stackingTraining['PosOrNeg'] = posOrNeg

#     stackingTraining['HeadlinesPol'] = polarityArr
#     stackingTraining['trueTrend'] = trueTrend

#     stackingTraining['predictionsProbCNN'] = predictionsProbCNN

#     allArr = [cnnDiff,polarityArr,trueTrend]
#     allPD = pd.DataFrame()

#     allPD['cnnDiff'] = cnnDiff
#     #allPD['PosOrNeg'] = posOrNeg
#     allPD['HeadlinesPol'] = polarityArr
#     allPD['trueTrend'] = trueTrend
#     print(trueTrend)
#     print('1',cnnDiff)
#     stackModelTrain = pd.DataFrame(index=actualEntriesTNI)


#     stackModelTrain['1-D CNN-lstm Predictions'] = cnnDiff
#     stackModelTrain['Polarity Predictions'] = polarityArr
#     stackModelTrain['Ground Truth'] = trueTrend
#     stackModelTrain['Polarity Scores'] = polarityScores
#     stackModelTrain['predictionsProbCNN'] = predictionsProbCNN
#     stackModelTrain.to_csv('stackModelTrain_'+ticker+'.csv',encoding = 'utf-8-sig')
#     filename = 'stackModelTrain_'+ticker+'.csv'

#     loadedStackData= pd.read_csv('/content/drive/MyDrive/2D-CNN_output/'+filename, index_col=0)
#     # from google.colab import files
#     # files.download(filename)

# newDates

forecastingFlag

##non func ver part 2

## COMMENT: THIS CELL RUNS THE LSTM / ARIMA WORKFLOW FOR ALL TESTING DATES

print('completed data prep \nBeginning Model Training & Predictions')
# outputDf = tpcNewXTest(dfNextDayClose,enc1,enc2,nextDayNorm,newDates[0],newDates[1],newDates[2])
dfPrevDayClose={}
dfPrevDayClose[ticker] = dfObserve[ticker]["PrevDayClose"]

outputDf = tpcNewXTest(dfPrevDayClose, enc1, prevDayNorm, X_test, Y_test, newDates, forecastingFlag)
if _SAVE_VIZ:
    _viz_dump()

# actualDf = outputDf[0]
# print('completed model')

outputDf

# outputDf[0].shape # n stocks * 4

# newDates

# outputDf[0].reshape(len(newDates), len(tickers))

# outputDf[1].reshape(len(newDates), len(tickers))[0]

outputDf[0]

outputDf[0].reshape(len(newDates), len(tickers))

# outputDf[0].reshape(len(newDates), len(tickers))[:, 1]  # notebook debug residue, unsafe with <2 tickers

outputDf_d = {}  # Dictionary to store DataFrames for each ticker

actual = outputDf[3]
NextDayInfoNorm = outputDf[4]

for num_col, ticker in enumerate(tickers):
    outputDf_d[ticker] = pd.DataFrame(index=newDates)
    outputDf_d[ticker]['predicted_CNN'] = outputDf[0].reshape(len(newDates), len(tickers))[:, num_col]
    print(num_col)
    outputDf_d[ticker]['predictedNormCNN'] = outputDf[1].reshape(len(newDates), len(tickers))[:, num_col]
    outputDf_d[ticker]['predictionsProbCNN'] = outputDf[2].reshape(len(newDates), len(tickers))[:, num_col]
    outputDf_d[ticker]['actual'] = actual[:, num_col]
    outputDf_d[ticker]['NextDayInfoNorm'] = NextDayInfoNorm[:, num_col]

    print(outputDf_d[ticker])

# names

import pandas as pd

# Assuming outputDf contains the arrays mentioned
# Assuming tickers is a list of ticker names

# Iterate over each ticker
for ticker in tickers:

    df = outputDf_d[ticker]

    filename = f"stackModelTrain_{ticker}.csv"
    # df.to_csv('/home/ubuntu/2D-CNN/2d-CNN_output/'+ trend + '_' + filename, index_label='Date')

for ticker in tickers:
    df = dfObserve[ticker].reset_index()
    df['diff'] = df['NextDayClose'] - df['close']
    df['diff'] = (df['diff'] > 0).astype(int)
    
    data = outputDf_d[ticker]
    data.index = pd.to_datetime(data.index)
    data['date'] = data.index.date
    
    # 修正預測方向的計算：避免look-ahead bias
    # 使用當前預測值與前一天預測值的差異來判斷方向
    data['diff_p'] = (data['predicted_CNN'] > 0.5).astype(int)  # 假設0.5為分界線
    
    # Convert datetime columns
    data['date'] = pd.to_datetime(data['date'])
    df['date'] = pd.to_datetime(df['date'])

    # Merge dataframes
    merged_df = pd.merge(data, df[['date', 'diff']], on='date', how='left')
    print(f"Merged dataframe for {ticker}:")
    print(merged_df.head())
    
    filename = f"stackModelTrain_{ticker}.csv"
    # merged_df.to_csv('D:/2DCNN/2d-CNN_output/' + trend + '_' + filename, index=False)
    merged_df.to_csv(_OUT + trend + '_' + filename, index=False)
    print(f"Saved results for {ticker} to {filename}")

from sklearn.metrics import confusion_matrix

for ticker in tickers:
  # data = pd.read_csv('D:/2DCNN/2d-CNN_output/' + trend + '_' + 'stackModelTrain_' + ticker + '.csv')
  data = pd.read_csv(_OUT + trend + '_' + 'stackModelTrain_' + ticker + '.csv')
  y_true = data['diff']
  y_pred = data['diff_p']

  print(confusion_matrix(y_true, y_pred))
