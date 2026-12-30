#!/usr/bin/env bash
# Run the 11 baseline models for all 18 tickers and both trends.
# Usage: bash baseline/run_all_baselines.sh
#   PYBIN=/path/to/python overrides the interpreter.
set -uo pipefail
cd "$(dirname "$0")/.."

PYBIN=${PYBIN:-python}
TICKERS="ADBE AMT AMZN ATVI BIO CVS EBAY GOOG IBM JNJ JPM NDAQ NFLX NVDA PLD SBUX SCHW VICI"
LOG_DIR=outputs/logs
mkdir -p "$LOG_DIR"

for TICKER in $TICKERS; do
  for TREND in downtrend uptrend; do
    LOG="$LOG_DIR/${TICKER}_${TREND}_baseline.log"
    if "$PYBIN" baseline/baseline.py --ticker "$TICKER" --trend "$TREND" > "$LOG" 2>&1; then
      echo "OK     $TICKER $TREND"
    else
      echo "FAILED $TICKER $TREND (see $LOG)"
    fi
  done
done
