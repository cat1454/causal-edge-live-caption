#!/usr/bin/env bash
# Handoff 02/12 §7.1-7.3, queued after scripts/run_pt_c1_seeds.sh:
#   seed summary + config choice -> test scored ONCE for the chosen C1 (canonical seed run) -> E5 prefix runs.
# E5 uses the chosen C1 flags plus the previous-caption prefix, dropped with p in {0.5, 0.3, 0}.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=.venv/Scripts/python.exe
FEATS=D:/datasets/anet_clip_l14_1fps
LOG=output/pt_c1/e5.log

until grep -q "seeds done" output/pt_c1/seeds.log 2>/dev/null; do sleep 60; done

echo "$(date +%H:%M) doctor" >> "$LOG"
"$PY" -m scripts.harness_doctor --strict >> "$LOG" 2>&1 || { echo "$(date +%H:%M) doctor FAILED, stop" >> "$LOG"; exit 1; }
"$PY" -m scripts.summarize_pt_c1_seeds >> "$LOG" 2>&1 || { echo "$(date +%H:%M) seed summary FAILED, stop" >> "$LOG"; exit 1; }
read -r -a FLAGS < output/pt_c1/SEEDS_CHOSEN_FLAGS.txt
CANON=$("$PY" -c "import json;print(json.load(open('output/pt_c1/SEEDS_SUMMARY.json'))['canonical_run'])")

if [ ! -f "output/pt_c1/$CANON/test/TEST_REPORT.json" ]; then
  echo "$(date +%H:%M) test once: $CANON" >> "$LOG"
  "$PY" -u -m scripts.eval_pt_c1_test --ckpt "output/pt_c1/$CANON/best.pt" --features-dir "$FEATS" \
    --out-dir "output/pt_c1/$CANON/test" >> "$LOG" 2>&1
  echo "$(date +%H:%M) test rc=$?" >> "$LOG"
fi

for drop in 0.5 0.3 0; do
  name="e5_prefix_d${drop/./}"
  if [ -f "output/pt_c1/$name/result.json" ]; then echo "skip $name" >> "$LOG"; continue; fi
  mkdir -p "output/pt_c1/$name"
  echo "$(date +%H:%M) start $name ${FLAGS[*]} --prefix-len 40 --prefix-drop $drop" >> "$LOG"
  "$PY" -u -m scripts.train_pt_c1 --features-dir "$FEATS" --out-dir "output/pt_c1/$name" "${FLAGS[@]}" \
    --prefix-len 40 --prefix-drop "$drop" > "output/pt_c1/$name/train.log" 2>&1
  echo "$(date +%H:%M) end $name rc=$?" >> "$LOG"
done
echo "$(date +%H:%M) e5 done" >> "$LOG"
