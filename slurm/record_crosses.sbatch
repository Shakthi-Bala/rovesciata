#!/bin/bash
# Record crosses delivered by a crosser policy (tools/eval_cross.py) for the linked kick task.
#   CKPT=<crosser model.pt> OUT=outputs/eval/<name> N=1024 sbatch slurm/record_crosses.sbatch
#   TASK=G1-Pass-Ball-Flat NPZ=data/motions/ronaldo_pass.npz CKPT=... OUT=... sbatch slurm/record_crosses.sbatch
#SBATCH -J cross_rec
#SBATCH -p short
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o logs/slurm/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source slurm/env_mjlab.sh
$MJPY tools/eval_cross.py --checkpoint-file "${CKPT:?}" --motion-file "${NPZ:-data/motions/cross_carvajal_full.npz}" \
  --task "${TASK:-G1-Cross-Ball-Flat}" ${ARGS:-} \
  --num-envs "${N:-1024}" --seed "${SEED:-11}" --out "${OUT:?}"
