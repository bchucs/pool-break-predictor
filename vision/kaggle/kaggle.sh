#!/usr/bin/env bash
# Train the vision models on Kaggle from the command line.
# Needs the Kaggle CLI, signed in (uv tool install kaggle; kaggle auth login),
# and KAGGLE_USER set to your Kaggle username.
#
#   kaggle.sh data              upload vision/colab/data3d_any.zip as the private dataset pool-vision-data (once)
#   kaggle.sh progress PATH     upload saved progress (a runs_any folder or zip) as the private dataset pool-vision-progress
#   kaggle.sh train             start a training run on a Kaggle GPU; it keeps going with the Mac off
#   kaggle.sh status            is the run still going?
#   kaggle.sh fetch             download the run's weights, results and log to vision/out/kaggle/output
#
# A run stops itself before Kaggle's 12-hour limit. To carry on: fetch, progress vision/out/kaggle/output, train.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
STAGE=$ROOT/vision/out/kaggle
: "${KAGGLE_USER:?set KAGGLE_USER to your Kaggle username first, e.g. export KAGGLE_USER=yourname}"
DATA=$KAGGLE_USER/pool-vision-data
PROG=$KAGGLE_USER/pool-vision-progress
KERNEL=$KAGGLE_USER/pool-vision-train

meta() {  # folder slug
  printf '{"title": "%s", "id": "%s/%s", "licenses": [{"name": "CC0-1.0"}]}\n' "$2" "$KAGGLE_USER" "$2" > "$1/dataset-metadata.json"
}
ready() {  # the status call can answer 403 for a dataset you own, so also try listing its files
  kaggle datasets status "$1" 2>&1 | grep -qi ready || kaggle datasets files "$1" >/dev/null 2>&1
}
wait_ready() {  # Kaggle processes an upload for a while before a notebook can use it
  for _ in $(seq 120); do
    s=$(kaggle datasets status "$1" 2>&1 || true)
    echo "  $1: $s"
    case "$s" in
      *[Rr]eady*) return 0 ;;
      *"Client Error"*) kaggle datasets files "$1" >/dev/null 2>&1 && { echo "  its files are listed, so it's ready"; return 0; } ;;
      *rror*) return 1 ;;
    esac
    sleep 30
  done
  echo "Still not ready after an hour; check https://www.kaggle.com/datasets/$1"; return 1
}

case "${1:-}" in
data)
  d=$STAGE/data; rm -rf "$d"; mkdir -p "$d"
  ln "$ROOT/vision/colab/data3d_any.zip" "$d/"  # a hard link, not a 5 GB copy
  meta "$d" pool-vision-data
  kaggle datasets create -p "$d"
  wait_ready "$DATA" ;;
progress)
  src=${2:?give the runs_any folder (or its zip) to upload}
  d=$STAGE/progress; rm -rf "$d"; mkdir -p "$d"
  if [ -d "$src" ]; then  # only what resuming needs, not the plots
    (cd "$src" && zip -qr "$d/progress.zip" . -i '*/weights/last.pt' '*/weights/best.pt' '*/results.csv' '*/args.yaml' '*/finished')
  else
    cp "$src" "$d/progress.zip"
  fi
  unzip -l "$d/progress.zip" | grep -E "last.pt|finished" || { echo "No last.pt in $src"; exit 1; }
  meta "$d" pool-vision-progress
  if ready "$PROG"; then
    kaggle datasets version -p "$d" -m "progress $(date +%Y-%m-%d_%H%M)"
  else
    kaggle datasets create -p "$d"
  fi
  wait_ready "$PROG" ;;
train)
  d=$STAGE/kernel; rm -rf "$d"; mkdir -p "$d"
  cp "$HERE/train_pool_vision.ipynb" "$d/"
  ready "$DATA" || { echo "Upload the data first: kaggle.sh data"; exit 1; }
  src="\"$DATA\""
  if ready "$PROG"; then src="$src, \"$PROG\""; else echo "No pool-vision-progress dataset: every model starts from scratch."; fi
  cat > "$d/kernel-metadata.json" <<EOF
{"id": "$KERNEL", "title": "pool-vision-train", "code_file": "train_pool_vision.ipynb",
 "language": "python", "kernel_type": "notebook", "is_private": "true",
 "enable_gpu": "true", "enable_internet": "true", "machine_shape": "NvidiaTeslaT4",
 "dataset_sources": [$src], "competition_sources": [], "kernel_sources": [], "model_sources": []}
EOF
  kaggle kernels push -p "$d" --accelerator NvidiaTeslaT4
  echo "Watch it at https://www.kaggle.com/code/$KERNEL or with: kaggle.sh status" ;;
status)
  kaggle kernels status "$KERNEL" ;;
fetch)
  d=$STAGE/output; mkdir -p "$d"
  kaggle kernels output "$KERNEL" -p "$d" -o --page-size 200 \
    --file-pattern '.*(last\.pt|best\.pt|results\.csv|args\.yaml|finished|STATUS\.txt|\.log)$'
  cat "$d/STATUS.txt" 2>/dev/null || echo "No STATUS.txt yet: the run may still be going or may have failed (see the .log in $d)." ;;
*)
  sed -n '2,13p' "$0"; exit 1 ;;
esac
