#!/usr/bin/env bash
# No-network sandbox entrypoint. Reads flat images from $DATA_DIR, writes
# $OUT_CSV (id,label). All weights are baked into the image. [SOTA_V3]
set -euo pipefail

CONFIG="${FREUID_CONFIG:-/app/configs/sota_dinov3_lora.yaml}"
DATA_DIR="${DATA_DIR:-/data}"
OUT_CSV="${OUT_CSV:-/submissions/submission.csv}"
VARIANT="${VARIANT:-plain}"

# Default weights: the last-3-epoch self-ensemble (ep*.pt) if baked, else best.pt.
if [ -n "${FREUID_WEIGHTS:-}" ]; then
  WEIGHTS="$FREUID_WEIGHTS"
else
  eps="$(ls /app/models/ep*.pt 2>/dev/null | sort -V | tail -n 3 | paste -sd, - || true)"
  WEIGHTS="${eps:-/app/models/best.pt}"
fi

echo "FREUID inference  |  variant=${VARIANT}  config=${CONFIG}"
echo "  weights=${WEIGHTS}"
echo "  data=${DATA_DIR}  ->  out=${OUT_CSV}"

mkdir -p "$(dirname "$OUT_CSV")"

# Documented inference-time variants (see README). Both reproduce from the SAME
# frozen weights — this is inference orchestration only, allowed after code freeze.
EXTRA_ARGS=()
case "$VARIANT" in
  plain)  ;;                                   # rank-averaged ensemble + hflip TTA (cfg.tta)
  single) eps=""; WEIGHTS="${FREUID_WEIGHTS:-/app/models/best.pt}";;  # last epoch only
  *) echo "unknown VARIANT=$VARIANT" >&2; exit 2;;
esac

python -m freuid.infer \
  --config  "$CONFIG" \
  --weights "$WEIGHTS" \
  --test-dir "$DATA_DIR" \
  --out     "$OUT_CSV" \
  "${EXTRA_ARGS[@]}"

echo "Done. Wrote ${OUT_CSV}"
