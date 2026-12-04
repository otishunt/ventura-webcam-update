#!/bin/bash
# Background-swap prep for M2 (m2.aug.bg_p): person masks for every real crop (and for the
# accepted edits + source crops of the synthetic runs given in SYN), then the indoor
# background pool from Places365. CPU only, no image editing.
#   sbatch slurm/bg_prep.slurm
#   sbatch --export=ALL,SYN="/work/hdd/bjeg/meme-pose/work/synthetic/batch1b/synthetic_frames.csv" slurm/bg_prep.slurm
# Places365 must be unpacked first under $MEMEPOSE_ROOT/places365 (val_256/, places365_val.txt,
# categories_places365.txt, IO_places365.txt); see memepose/generate/backgrounds.py.
#SBATCH --job-name=memepose-bgprep
#SBATCH --partition=cpu
#SBATCH --account=bjeg-delta-cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --constraint="scratch"
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
set -euo pipefail
source slurm/common.sh
CONFIG=${CONFIG:-configs/delta.yaml}
BG=$(python -c "import sys; from memepose.config import load_config; print(load_config(sys.argv[1]).path('backgrounds'))" "$CONFIG")
if [ ! -f "$BG" ] || [ -n "${FORCE:-}" ]; then
  srun python -m memepose.generate.backgrounds --places "$MEMEPOSE_ROOT/places365" --out "$BG" --n "${NBG:-6000}"
fi
srun python -m memepose.generate.masks --config "$CONFIG" ${SYN:+--synthetic-images $SYN} ${EXTRA:-}
