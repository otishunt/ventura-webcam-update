#!/bin/bash
# M1 (landmark GRU) under the person-level splits on Delta, 3 seeds, like slurm/m2.slurm.
# (The Mac can run M1 too; this is for running several arms side by side.)
#   sbatch --export=ALL,TAG=aug_4p slurm/m1.slurm                                        # classic aug (control)
#   sbatch --export=ALL,TAG=nm_4p,EXTRA="--set m1.aug.nearmiss_p=0.2" slurm/m1.slurm     # + near-miss windows
#SBATCH --job-name=memepose-m1
#SBATCH --partition=gpuA40x4,gpuA100x4,gpuH200x8
#SBATCH --account=bjeg-delta-gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --gpu-bind=closest
#SBATCH --mem=60G
#SBATCH --constraint="scratch"
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
set -euo pipefail
source slurm/common.sh
CONFIG=${CONFIG:-configs/delta.yaml}
SPLIT=${SPLIT:-lopo}
SEEDS=${SEEDS:-"0 1 2"}
RUNS=$(python -c "import sys; from memepose.config import load_config; print(load_config(sys.argv[1]).path('runs'))" "$CONFIG")
for s in $SEEDS; do
  NAME="m1_${SPLIT}${TAG:+_$TAG}_s${s}"
  if [ -f "$RUNS/$NAME/metrics.json" ] && [ -z "${FORCE:-}" ]; then
    echo "== $NAME already has metrics.json, skipping"
    continue
  fi
  srun python -m memepose.evaluate --config "$CONFIG" --model m1 --split "$SPLIT" --seed "$s" \
    --name "$NAME" ${EXTRA:-}
done
srun python -m memepose.report --config "$CONFIG"
