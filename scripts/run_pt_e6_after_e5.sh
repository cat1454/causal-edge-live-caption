#!/usr/bin/env bash
# E8 dev eval, then E6 (VLM reference ceiling); both need the GPU alone: wait for the E5 queue, E8, E6 smoke on 2 videos, then the 500-video run.
# Stops (does not start E6) if the E5 queue reports a failure.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=.venv/Scripts/python.exe
LOG=output/pt_e6_queue.log
until grep -qE "e5 done|FAILED" output/pt_c1/e5.log 2>/dev/null; do sleep 120; done
if grep -q "FAILED" output/pt_c1/e5.log; then echo "$(date +%H:%M) E5 queue failed, E6 not started" >> "$LOG"; exit 1; fi
# E8 (decoding variants, dev only, ~15 min) runs first; a failure is logged but does not block E6.
if [ ! -f output/pt_e8/E8_DEV_REPORT.json ]; then
  echo "$(date +%H:%M) e8 dev eval" >> "$LOG"
  "$PY" -u -m scripts.e8_decoding_dev_pt --ckpt output/pt_c1/main_s22/best.pt \
    --features-dir D:/datasets/anet_clip_l14_1fps --out-dir output/pt_e8 > output/pt_e8.log 2>&1
  echo "$(date +%H:%M) e8 rc=$?" >> "$LOG"
fi
echo "$(date +%H:%M) smoke" >> "$LOG"
"$PY" -u -m scripts.e6_vlm_ceiling_pt --limit-videos 2 --out-dir output/pt_e6_smoke >> "$LOG" 2>&1 \
  || { echo "$(date +%H:%M) smoke FAILED, stop" >> "$LOG"; exit 1; }
echo "$(date +%H:%M) full run" >> "$LOG"
"$PY" -u -m scripts.e6_vlm_ceiling_pt --n-videos 500 --window-sec 32 --max-frames 8 --out-dir output/pt_e6 >> "$LOG" 2>&1
echo "$(date +%H:%M) e6 done rc=$?" >> "$LOG"
