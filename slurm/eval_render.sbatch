#!/bin/bash
# Evaluate + render a trained checkpoint (tools/eval_render_local.py), e.g. a custom camera for the README.
#   CKPT=<model.pt> NPZ=data/motions/<motion>.npz OUT=outputs/eval/<name> \
#     ARGS="--cam-azimuth 259 --cam-elevation -8 --cam-distance 2.8 --extra-envs 0" sbatch slurm/eval_render.sbatch
#SBATCH -J eval_render
#SBATCH -p short
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o logs/slurm/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source slurm/env_mjlab.sh
$MJPY tools/eval_render_local.py --task "${TASK:-Mjlab-Tracking-Flat-Unitree-G1}" --checkpoint-file "${CKPT:?}" \
  --motion-file "${NPZ:?}" --output-dir "${OUT:?}" ${ARGS:-}
