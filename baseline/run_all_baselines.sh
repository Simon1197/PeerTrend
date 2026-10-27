#!/usr/bin/env bash
# run_all_baselines.sh — run baseline_price.py (no news) and baseline_news.py
# (news-dependent) for all tickers, then portfolio analysis.
# Ticker list and defaults come from experiment.env.

set -uo pipefail
cd "$(dirname "$0")"

source experiment.env   # TICKERS, PYBIN, window defaults

mkdir -p outputs/logs
LOG_DIR="outputs/logs"
TIMING_LOG="$LOG_DIR/timing_baselines.log"

TRENDS=(downtrend uptrend)
SCRIPTS=(baseline)

echo "=== Baseline run started: $(date) ===" | tee -a "$TIMING_LOG"

for SCRIPT in "${SCRIPTS[@]}"; do
  for TICKER in $TICKERS; do
    for TREND in "${TRENDS[@]}"; do
      TICKER_LOWER=$(echo "$TICKER" | tr '[:upper:]' '[:lower:]')

      LOG_FILE="$LOG_DIR/${TICKER_LOWER}_${TREND}_${SCRIPT}.log"
      echo "" | tee -a "$TIMING_LOG"
      echo ">>> START $SCRIPT $TICKER $TREND — $(date)" | tee -a "$TIMING_LOG"
      START_SEC=$SECONDS

      "$PYBIN" ${SCRIPT}.py \
        --ticker "$TICKER" \
        --trend  "$TREND" \
        2>&1 | tee "$LOG_FILE" \
      && EXIT_CODE=0 || EXIT_CODE=$?

      ELAPSED=$(( SECONDS - START_SEC ))
      MINS=$(( ELAPSED / 60 ))
      SECS=$(( ELAPSED % 60 ))

      if [ "$EXIT_CODE" -eq 0 ]; then
        echo "<<< END   $SCRIPT $TICKER $TREND — $(date) | elapsed ${MINS}m${SECS}s | OK" | tee -a "$TIMING_LOG"
      else
        echo "<<< END   $SCRIPT $TICKER $TREND — $(date) | elapsed ${MINS}m${SECS}s | FAILED (exit $EXIT_CODE)" | tee -a "$TIMING_LOG"
      fi
    done
  done
done

echo "" | tee -a "$TIMING_LOG"
echo "=== All baseline runs done: $(date) ===" | tee -a "$TIMING_LOG"

# ── Portfolio analysis ─────────────────────────────────────────────────────────
echo "" | tee -a "$TIMING_LOG"
echo "=== Portfolio analysis start: $(date) ===" | tee -a "$TIMING_LOG"

for OUT_SUB in baseline_nn baseline_text; do
  for TICKER in $TICKERS; do
    for TREND in "${TRENDS[@]}"; do
      TICKER_LOWER=$(echo "$TICKER" | tr '[:upper:]' '[:lower:]')

      PREDS=$(ls outputs/stock_info/${OUT_SUB}/new_prediction_${TICKER_LOWER}_${TREND}_*.csv 2>/dev/null || true)
      if [ -z "$PREDS" ]; then
        echo "[SKIP portfolio] $OUT_SUB $TICKER $TREND — no prediction files" | tee -a "$TIMING_LOG"
        continue
      fi

      PRED_ARGS=""
      for P in $PREDS; do
        PRED_ARGS="$PRED_ARGS --predictions $P"
      done

      echo ">>> Portfolio $OUT_SUB $TICKER $TREND — $(date)" | tee -a "$TIMING_LOG"
      "$PYBIN" portfolio_analysis.py \
        --ticker "$TICKER" \
        --trend  "$TREND" \
        $PRED_ARGS \
        --initial-money 10000 \
        --max-stocks 1 5 10 \
        2>&1 | tee "$LOG_DIR/${TICKER_LOWER}_${TREND}_${OUT_SUB}_portfolio.log" \
      && echo "    portfolio OK" | tee -a "$TIMING_LOG" \
      || echo "    portfolio FAILED" | tee -a "$TIMING_LOG"
    done
  done
done

echo "=== Portfolio analysis done: $(date) ===" | tee -a "$TIMING_LOG"
