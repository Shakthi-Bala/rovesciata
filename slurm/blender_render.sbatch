#!/bin/bash
# Broadcast-style Cycles video of a dumped rollout (tools/blender_render.py): PNG frames at 50 fps
# -> mp4 with a REPLAY caption on the slow-motion shots + a README gif.
#   SCENE=outputs/eval/<run>/blender NAME=goal_stadium sbatch slurm/blender_render.sbatch
#   ACTORS=outputs/eval/full_move2/actors.json NAME=full_move2 ARGS="--ovation 1.0" sbatch ...  # full move
#   ARGS="--samples 64 --res 1280x720" ...   # faster draft
#SBATCH -J blender
#SBATCH -p short
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH -t 08:00:00
#SBATCH -o logs/slurm/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
BLENDER=${BLENDER:-$HOME/blender-5.1.2-linux-x64/blender}
# GPU nodes lack a few X client libs that Blender links against (copied from conda pkgs)
export LD_LIBRARY_PATH=/scratch/$USER/envs/blender_xlibs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
FF=${FF:-$HOME/miniconda3/envs/cv/bin/ffmpeg}
OUT=outputs/blender/${NAME:?}
mkdir -p "$OUT"
[[ -n ${RESUME:-} ]] || rm -f "$OUT"/frame_*.png   # RESUME=1: keep frames, render the rest
START=$(date +%s)
if [[ -z ${SCENE:-} && -n ${ACTORS:-} ]]; then  # full-move scenes name their kicker rollout
  SCENE=$(python3 -c "import json;print(json.load(open('$ACTORS'))['kicker_dir'])")
fi
[[ -n ${ACTORS:-} ]] && ARGS="--actors $ACTORS ${ARGS:-}"
$BLENDER -b --factory-startup -P tools/blender_render.py -- --scene "${SCENE:?}" --out "$OUT" ${RESUME:+--skip-existing} ${ARGS:-} 2>&1 \
  | grep -vE "HIPEW|^Fra:|Synchronizing|Updating|Loading render kernels|Saved:|Time:|Remaining" || true
N=$(ls "$OUT"/frame_*.png | wc -l)
echo "[render] $N frames in $(( ($(date +%s) - START) / 60 )) min"
# REPLAY caption from the first replay frame on (shots.json), light vignette
read R0 R1 < <(python3 -c "
import json;s=json.load(open('$OUT/shots.json'));r=[x for x in s if x['shot'].startswith('replay')]
print(r[0]['first_frame']-1, r[-1]['first_frame']+r[-1]['frames']-2)")
FONT=/scratch/$USER/envs/fonts/DejaVuSans-Bold.ttf   # GPU nodes have no system fonts
$FF -loglevel error -y -framerate 50 -i "$OUT/frame_%04d.png" \
  -vf "vignette=PI/6,drawtext=fontfile=$FONT:text='REPLAY':x=w*0.04:y=h*0.06:fontsize=h*0.045:fontcolor=white:box=1:boxcolor=0x0b2a6bcc:boxborderw=18:enable='between(n\,$R0\,$R1)'" \
  -c:v libx264 -preset slow -crf 17 -pix_fmt yuv420p "$OUT/$NAME.mp4"
$FF -loglevel error -y -i "$OUT/$NAME.mp4" -vf scale=1280:-2 -c:v libx264 -crf 24 -pix_fmt yuv420p "$OUT/${NAME}_720p.mp4"
python3 tools/notify.py --color blue --title "🎬 Stadium render done: $NAME" "$N frames, $(( ($(date +%s) - START) / 60 )) min" "$OUT/${NAME}_720p.mp4" || true
