#!/bin/bash
# Cycles render of a dumped rollout (tools/blender_render.py) -> PNG frames -> mp4 + README gif.
#   SCENE=outputs/eval/<run>/blender NAME=goal_cycles sbatch slurm/blender_render.sbatch
#   (extra args to blender_render.py: ARGS="--samples 128 --frames 0:120")
#SBATCH -J blender
#SBATCH -p short
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o logs/slurm/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
BLENDER=${BLENDER:-$HOME/blender-5.1.2-linux-x64/blender}
# GPU nodes lack a few X client libs that Blender links against (copied from conda pkgs)
export LD_LIBRARY_PATH=/scratch/$USER/envs/blender_xlibs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PATH=/scratch/$USER/envs/bin_extra:$PATH   # ffmpeg
OUT=outputs/blender/${NAME:?}
rm -f "$OUT"/frame_*.png
$BLENDER -b --factory-startup -P tools/blender_render.py -- --scene "${SCENE:?}" --out "$OUT" ${ARGS:-} 2>&1 \
  | grep -vE "HIPEW|^Fra:.*Sample|Synchronizing|Updating|Loading render kernels"
FPS=${FPS:-25}   # 50 Hz sim at 2x slow motion
ffmpeg -v error -y -framerate $FPS -i "$OUT/frame_%04d.png" -c:v libx264 -pix_fmt yuv420p -crf 18 "$OUT/$NAME.mp4"
python3 tools/notify.py --color blue --title "🎬 Cycles render done: $NAME" "$(ls "$OUT"/frame_*.png | wc -l) frames" "$OUT/$NAME.mp4" || true
