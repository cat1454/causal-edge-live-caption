#!/usr/bin/env bash
# Seed repeats for the two leading C1 configs, so dev differences can be judged against run-to-run noise.
# Starts after the E4 queue has finished; each run is skipped if its result.json exists.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=.venv/Scripts/python.exe
FEATS=D:/datasets/anet_clip_l14_1fps

until grep -q "queue done" output/pt_c1/queue.log 2>/dev/null; do sleep 60; done

run() {
  local name=$1; shift
  if [ -f "output/pt_c1/$name/result.json" ]; then echo "skip $name"; return; fi
  mkdir -p "output/pt_c1/$name"
  echo "$(date +%H:%M) start $name $*"
  "$PY" -u -m scripts.train_pt_c1 --features-dir "$FEATS" --out-dir "output/pt_c1/$name" "$@" \
    > "output/pt_c1/$name/train.log" 2>&1
  echo "$(date +%H:%M) end $name rc=$?"
}

for seed in 11 22; do
  run "nomargin_s$seed" --epochs 4 --margin-weight 0 --seed "$seed"
  run "main_s$seed" --epochs 4 --seed "$seed"
done
echo "$(date +%H:%M) seeds done"
