#!/usr/bin/env bash
# Train the proposed model and its two ablation variants, one run each:
#   proposed       one model per cluster
#   no_clustering  one model for all 18 stocks
#   no_lstm        clusters as in proposed, CNN2D_LSTM_ARCH=none
# Usage: bash ablation/run_ablation.sh      (then: python ablation/summarize_ablation.py)
#   VARIANTS="proposed no_lstm"  TRENDS="uptrend"  restrict the runs
#   PYBIN=/path/to/python overrides the interpreter.
# Finished runs are skipped, so the script can be restarted.
set -uo pipefail
cd "$(dirname "$0")/.."

PYBIN=${PYBIN:-python}
VARIANTS=${VARIANTS:-"proposed no_clustering no_lstm"}
TRENDS=${TRENDS:-"uptrend downtrend"}
OUT=${OUT:-outputs/ablation_runs}

C1=adbe,ibm
C2=pld,vici
C3=atvi,goog,nflx,amzn,ebay,sbux,jpm,ndaq,schw,bio,jnj,cvs,nvda,amt

run() {  # variant group tickers trend arch
  local d="$OUT/$1/$2"
  mkdir -p "$d/logs"
  [ -f "$d/logs/$4.done" ] && return
  if PYTHONUTF8=1 MPLBACKEND=Agg CNN2D_OUT_DIR="$d" CNN2D_LSTM_ARCH=$5 \
     "$PYBIN" multi_stock_d2-3-2_newtickers.py "$3" "$4" > "$d/logs/$4.log" 2>&1; then
    touch "$d/logs/$4.done"
    echo "OK     $1 $2 $4"
  else
    echo "FAILED $1 $2 $4 (see $d/logs/$4.log)"
  fi
}

for TREND in $TRENDS; do
  for V in $VARIANTS; do
    case $V in
      no_clustering) run "$V" all18 "$C1,$C2,$C3" "$TREND" "" ;;
      proposed|no_lstm)
        ARCH=""; [ "$V" = no_lstm ] && ARCH=none
        run "$V" c1 "$C1" "$TREND" "$ARCH"
        run "$V" c2 "$C2" "$TREND" "$ARCH"
        run "$V" c3 "$C3" "$TREND" "$ARCH" ;;
      *) echo "unknown variant: $V"; exit 1 ;;
    esac
  done
done
