#!/bin/bash
# Record Buffon's saves rolling out toward Carvajal (tools/record_parries.py).
#   CKPT=<keeper model.pt | run dir> [COPY_TO=data/crosses/buffon_parries.npz] OUT=outputs/eval/<name> [SHOTS=data/crosses/vazquez_shot2.npz N=512 ARGS=...] sbatch slurm/record_parries.sbatch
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
latest() {  # a checkpoint file, or a run dir/glob -> its last model_*.pt
  local d; d=$(ls -d $1 2>/dev/null | tail -1)
  if [[ -d $d ]]; then echo "$d/$(ls "$d" | grep '^model_' | sort -t_ -k2 -n | tail -1)"; else echo "$1"; fi
}
$MJPY tools/record_parries.py --task "${TASK:-G1-Keeper-Parry-Flat}" --checkpoint-file "$(latest "${CKPT:?}")" --cross-file "${SHOTS:-data/crosses/vazquez_shot2.npz}" \
  --num-envs "${N:-512}" --out "${OUT:?}" ${ARGS:-}
[[ -n ${COPY_TO:-} ]] && cp "$OUT/parries.npz" "$COPY_TO" && echo "[parries] -> $COPY_TO"
