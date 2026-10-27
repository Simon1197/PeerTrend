#!/bin/bash
# args: exp seed group tickers trend arch
cd /c/Users/joy09/2D-CNN/2dcnn_multi_stock
D=outputs/ablation/$1/$2/$3; mkdir -p $D/logs
[ -f $D/logs/$5.done ] && exit 0
PYTHONUTF8=1 CNN2D_SEED=${2#seed} CNN2D_OUT_DIR=$D CNN2D_LSTM_ARCH=$6 CNN2D_JOINT=1 \
 /c/Users/joy09/miniconda3/envs/2d-cnn/python.exe -u multi_stock_d2-3-2_newtickers.py $4 $5 > $D/logs/$5.log 2>&1 \
 && touch $D/logs/$5.done || echo "FAILED $*" >> outputs/ablation/failed.txt
