#!/bin/bash
# Record Buffon's saves rolling out toward Carvajal (tools/record_parries.py).
#   CKPT=<keeper model.pt> OUT=outputs/eval/<name> [SHOTS=data/crosses/vazquez_shot2.npz N=512 ARGS=...] sbatch slurm/record_parries.sbatch
#SBATCH -J parries
#SBATCH -p short
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH -t 00:40:00
#SBATCH -o logs/slurm/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source slurm/env_mjlab.sh
$MJPY tools/record_parries.py --checkpoint-file "${CKPT:?}" --cross-file "${SHOTS:-data/crosses/vazquez_shot2.npz}" \
  --num-envs "${N:-512}" --out "${OUT:?}" ${ARGS:-}
