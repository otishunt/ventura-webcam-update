#!/usr/bin/env bash
# Build web/model/ for the browser demo: the ViT as ONNX, the MediaPipe models the team's
# landmarks were extracted with, and the meme list. web/model/ is git-ignored: host it with the
# page (see web/README.md).
#   bash web/build.sh [RUN_DIR]     # default: the vit-bg final model, seed 0
set -euo pipefail
cd "$(dirname "$0")/.."
eval "$(/opt/anaconda3/bin/conda shell.bash hook)"
conda activate memepose
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

RUN=${1:-runs/final/m2_dinov2_s_all_syn_b1b_bg_s0}
mkdir -p web/model
python web/export_onnx.py "$RUN" web/model/vit.onnx
# The same .task files as training (models/mediapipe): pose_landmarker_full matches only the
# "latest" URL, not a pinned version, so the page serves its own copies.
for f in face_landmarker.task hand_landmarker.task pose_landmarker_full.task; do
  cp "models/mediapipe/$f" "web/model/$f"
done
python - <<'EOF'
import json, yaml
memes = yaml.safe_load(open("meme-recorder/config/memes.yaml"))["memes"]
out = {m["id"]: {"name": m["name"], "short": m.get("short", ""), "how": m.get("instruction", "")}
       for m in memes if m.get("active", True)}
json.dump(out, open("web/model/memes.json", "w"), indent=1)
print(f"wrote web/model/memes.json ({len(out)} memes)")
EOF
du -sh web/model/*
