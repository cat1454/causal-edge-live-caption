#!/usr/bin/env bash
# E7: YouCook2 second C1 benchmark queue (doctor -> prepare -> extract CLIP -> train C1 -> test once).
# Never downloads anything; requires ANN and VIDEOS to exist locally before running.
# Exposes --vocab-size (default 2048, smaller than ActivityNet's 3072 because YouCook2 has far fewer
# sentences; pass `--vocab-size N` or set `VOCAB_SIZE=N`). Training reads flags from
# output/pt_c1/SEEDS_CHOSEN_FLAGS.txt (currently `--epochs 4`).
set -u
cd "$(dirname "$0")/.." || exit 1

PY=.venv/Scripts/python.exe
ANN="${ANN:-D:/datasets/youcook2/youcookii_annotations_trainval.json}"
VIDEOS="${VIDEOS:-D:/datasets/youcook2/raw_videos}"
FEATS="${FEATS:-D:/datasets/youcook2_clip_l14_1fps}"
VOCAB_SIZE="${VOCAB_SIZE:-2048}"
PREP_DIR=output/pt_e7
RUN_DIR=output/pt_c1/e7_youcook2_main
LOG="$PREP_DIR/e7.log"

while [ $# -gt 0 ]; do
  case "$1" in
    --vocab-size)
      if [ $# -lt 2 ]; then echo "ERROR: --vocab-size requires a value" >&2; exit 2; fi
      VOCAB_SIZE="$2"; shift 2 ;;
    --vocab-size=*)
      VOCAB_SIZE="${1#*=}"; shift ;;
    *)
      echo "ERROR: unknown argument: $1" >&2; exit 2 ;;
  esac
done

missing=0
if [ ! -f "$ANN" ]; then
  echo "ERROR: missing YouCook2 annotation file: ANN=$ANN" >&2
  missing=1
fi
if [ ! -d "$VIDEOS" ]; then
  echo "ERROR: missing YouCook2 videos directory: VIDEOS=$VIDEOS" >&2
  missing=1
fi
if [ "$missing" -ne 0 ]; then
  echo "Provide ANN and VIDEOS locally before running E7 (no automatic downloads)." >&2
  exit 1
fi

mkdir -p "$PREP_DIR"

echo "$(date +%H:%M) doctor" >> "$LOG"
"$PY" -m scripts.harness_doctor --strict >> "$LOG" 2>&1 \
  || { echo "$(date +%H:%M) doctor FAILED, stop" >> "$LOG"; exit 1; }

if [ -f "$PREP_DIR/coverage.json" ] && [ -f "$PREP_DIR/all_ids.txt" ]; then
  echo "$(date +%H:%M) skip prepare ($PREP_DIR/coverage.json exists)" >> "$LOG"
else
  echo "$(date +%H:%M) start prepare" >> "$LOG"
  "$PY" -u -m scripts.prepare_youcook2_pt --ann "$ANN" --videos-root "$VIDEOS" --out-dir "$PREP_DIR" >> "$LOG" 2>&1 \
    || { echo "$(date +%H:%M) prepare FAILED, stop" >> "$LOG"; exit 1; }
  echo "$(date +%H:%M) end prepare" >> "$LOG"
fi

if [ -f "$PREP_DIR/extract.done" ]; then
  echo "$(date +%H:%M) skip extract ($PREP_DIR/extract.done exists)" >> "$LOG"
else
  echo "$(date +%H:%M) start extract -> $FEATS" >> "$LOG"
  "$PY" -u -m scripts.extract_pt_clip_features --videos-root "$VIDEOS" --ids-file "$PREP_DIR/all_ids.txt" \
    --out-dir "$FEATS" >> "$LOG" 2>&1 \
    || { echo "$(date +%H:%M) extract FAILED, stop" >> "$LOG"; exit 1; }
  date -u +%Y-%m-%dT%H:%M:%SZ > "$PREP_DIR/extract.done"
  echo "$(date +%H:%M) end extract" >> "$LOG"
fi

FLAGS=(--epochs 4)
if [ -f output/pt_c1/SEEDS_CHOSEN_FLAGS.txt ]; then
  read -r -a FLAGS < <(tr -d '\r' < output/pt_c1/SEEDS_CHOSEN_FLAGS.txt)
fi

if [ -f "$RUN_DIR/result.json" ]; then
  echo "$(date +%H:%M) skip train ($RUN_DIR/result.json exists)" >> "$LOG"
else
  mkdir -p "$RUN_DIR"
  echo "$(date +%H:%M) start train ${FLAGS[*]} --vocab-size $VOCAB_SIZE" >> "$LOG"
  "$PY" -u -m scripts.train_pt_c1 \
    --features-dir "$FEATS" \
    --out-dir "$RUN_DIR" \
    --ann "$PREP_DIR/ann_trainval.json" \
    --train-ids-file "$PREP_DIR/train_ids.txt" \
    --dev-ids-file "$PREP_DIR/dev_ids.txt" \
    --vocab-size "$VOCAB_SIZE" \
    "${FLAGS[@]}" > "$RUN_DIR/train.log" 2>&1 \
    || { echo "$(date +%H:%M) train FAILED, stop" >> "$LOG"; exit 1; }
  echo "$(date +%H:%M) end train" >> "$LOG"
fi

if [ -f "$RUN_DIR/test_youcook2/TEST_REPORT.json" ]; then
  echo "$(date +%H:%M) skip test ($RUN_DIR/test_youcook2/TEST_REPORT.json exists)" >> "$LOG"
else
  echo "$(date +%H:%M) start test once" >> "$LOG"
  "$PY" -u -m scripts.eval_pt_e7_test \
    --ckpt "$RUN_DIR/best.pt" \
    --features-dir "$FEATS" \
    --data-dir "$PREP_DIR" \
    --out-dir "$RUN_DIR/test_youcook2" >> "$LOG" 2>&1 \
    || { echo "$(date +%H:%M) test FAILED, stop" >> "$LOG"; exit 1; }
  echo "$(date +%H:%M) end test" >> "$LOG"
fi

echo "$(date +%H:%M) e7 done" >> "$LOG"
