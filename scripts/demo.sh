#!/usr/bin/env bash
# Live demo launcher (Mac). Works offline: the DINOv2 weights come from the local HF cache.
#   bash scripts/demo.sh [MODEL] [--debug] [other memepose.demo options]
#
# MODEL (default vit-bg: it worked best live on 2026-12-07), each the 3-seed final model trained on all 4 people (runs/final/):
#   vit      M2 DINOv2 ViT-S, syn_b1b recipe           (clip F1 0.754, 1.02 false triggers/min, LOPO)
#   vit-bg   same + background swap, smoother 0.7/0.5  (clip F1 0.780, 0.93/min at 0.7/14, LOPO)
#   gru      M1 landmark GRU, classic augmentation     (clip F1 0.804, 3.03/min, LOPO)
#   gru-nm   M1 GRU + near-miss windows                (clip F1 0.770, 1.92/min, LOPO)
#
#   bash scripts/demo.sh                  # fullscreen, debug overlay off (for the talk)
#   bash scripts/demo.sh gru --debug      # windowed, with fps / top classes / crop box
#   bash scripts/demo.sh vit --log a.csv  # also save per-frame probabilities (no images)
# Keys: q/Esc quit, d debug overlay, m mirror preview, f fullscreen.
set -euo pipefail
cd "$(dirname "$0")/.."
eval "$(/opt/anaconda3/bin/conda shell.bash hook)"
conda activate memepose
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

WHICH=vit-bg
if [[ $# -gt 0 && "$1" != -* ]]; then WHICH=$1; shift; fi
SET=()
case "$WHICH" in
  vit)    PREFIX=runs/final/m2_dinov2_s_all_syn_b1b ;;
  vit-bg) PREFIX=runs/final/m2_dinov2_s_all_syn_b1b_bg
          SET=(--set smoother.on_threshold=0.7 smoother.off_threshold=0.5) ;;
  gru)    PREFIX=runs/final/m1_all_aug ;;
  gru-nm) PREFIX=runs/final/m1_all_nm ;;
  *) echo "unknown model '$WHICH' (vit | vit-bg | gru | gru-nm)"; exit 1 ;;
esac
MODELS=("${PREFIX}_s0" "${PREFIX}_s1" "${PREFIX}_s2")
for m in "${MODELS[@]}"; do
  [[ -f "$m/fold0/model.pt" ]] || { echo "missing $m/fold0/model.pt (copy it from Delta, see docs/RUNBOOK.md)"; exit 1; }
done

MODE=(--present)
ARGS=()
for x in "$@"; do
  if [[ "$x" == "--debug" ]]; then MODE=(); else ARGS+=("$x"); fi
done
echo "demo: $WHICH (${PREFIX}_s{0,1,2})"
exec python -m memepose.demo --model "${MODELS[@]}" ${MODE[@]+"${MODE[@]}"} \
  ${SET[@]+"${SET[@]}"} ${ARGS[@]+"${ARGS[@]}"}
