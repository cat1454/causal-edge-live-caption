#!/usr/bin/env bash
# Queue of C1 runs (E3 short schedule + E4 loss ablations), one at a time on the local GPU.
# Each run is skipped if its result.json already exists, so the queue can be restarted.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=.venv/Scripts/python.exe
FEATS=D:/datasets/anet_clip_l14_1fps

while [ ! -f output/pt_c1/run01/result.json ]; do sleep 60; done

run() {
  local name=$1; shift
  if [ -f "output/pt_c1/$name/result.json" ]; then echo "skip $name"; return; fi
  mkdir -p "output/pt_c1/$name"
  echo "$(date +%H:%M) start $name $*"
  "$PY" -u -m scripts.train_pt_c1 --features-dir "$FEATS" --out-dir "output/pt_c1/$name" "$@" \
    > "output/pt_c1/$name/train.log" 2>&1
  echo "$(date +%H:%M) end $name rc=$?"
}

run run02_ep4 --epochs 4
run e4a_no_margin --epochs 4 --margin-weight 0
run e4b_random_neg --epochs 4 --hard-fraction 0
run e4c_no_word_dropout --epochs 4 --word-dropout 0
echo "$(date +%H:%M) queue done"
