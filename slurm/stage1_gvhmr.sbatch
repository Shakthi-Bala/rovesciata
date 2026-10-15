#!/bin/bash
# Stage 1a: broadcast clip -> SMPL-X world motion with GVHMR, for one chosen person.
#   1. trim the clip to frames [START, END] (native 25 fps)
#   2. select that person's YOLO track ids -> GVHMR preprocess/bbx.pt (skips GVHMR's
#      own "longest track" choice)
#   3. GVHMR demo (moving camera -> SimpleVO; verbose overlays for inspection)
#
#   sbatch slurm/stage1_gvhmr.sbatch                          # defaults = kick_side, Ronaldo
#   F_MM=200 TAG=f200 sbatch slurm/stage1_gvhmr.sbatch       # try a longer focal length
#   PREPROCESS_ONLY=1 sbatch slurm/stage1_gvhmr.sbatch        # boxes/ViTPose/features/VO only
#                                                             # (no SMPL-X body models needed)
#
# torch 2.3+cu121 in the GVHMR env has no Blackwell (sm_120) kernels -> L40S.
#SBATCH -J s1_gvhmr
#SBATCH -p short
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=gpu:L40S:1
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH -o logs/slurm/%x_%j.out

set -euo pipefail
ROOT=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
cd "$ROOT"

CLIP=${CLIP:-kick_side}
IDS=${IDS:-6}            # Ronaldo = track 6 in kick_side (see outputs/track/kick_side/tracks_sheet.jpg)
START=${START:-6}        # first frame with him fully in view
END=${END:-92}
F_MM=${F_MM:-}           # empty = GVHMR default intrinsics
TAG=${TAG:-default}
NAME=${CLIP}_f${START}-${END}_${TAG}
PY=/scratch/$USER/envs/gvhmr/bin/python
FF=${FF:-$HOME/miniconda3/envs/cv/bin/ffmpeg}
OUT=$ROOT/outputs/gvhmr
LOG=logs/slurm/${SLURM_JOB_NAME:-s1}_${SLURM_JOB_ID:-x}.out
notify() { python3 tools/notify.py "$@" || true; }
trap 'notify --color red --title "❌ Stage 1 (GVHMR) failed: $NAME" "Line $LINENO. Last log lines:
\`\`\`
$(grep -vE "it/s|%\|" "$LOG" 2>/dev/null | tail -6 | cut -c1-180)
\`\`\`"' ERR

# 1. trim (frame-exact, keep 25 fps)
TRIM=data/clips/${CLIP}_f${START}-${END}.mp4
if [[ ! -f $TRIM ]]; then
  $FF -loglevel error -y -i data/clips/$CLIP.mp4 \
    -vf "select='between(n\,$START\,$END)',setpts=N/25/TB" -r 25 -an \
    -c:v libx264 -crf 16 -pix_fmt yuv420p "$TRIM"
fi

# 2. track selection (detect once per clip)
TRK=outputs/track/$CLIP
[[ -f $TRK/tracks.json ]] || $PY tools/select_track.py detect --video data/clips/$CLIP.mp4 --out $TRK
$PY tools/select_track.py select --out $TRK --ids "$IDS" --start "$START" --end "$END" \
  --gvhmr-out "$OUT/$NAME"

# 3. GVHMR (cwd must be the GVHMR repo: its config paths are relative)
cp -n "$TRIM" "$OUT/$NAME.mp4" 2>/dev/null || true
cd third_party/GVHMR
ARGS=(--video "$OUT/$NAME.mp4" --output_root "$OUT" --verbose ${F_MM:+--f_mm $F_MM})
if [[ -n ${PREPROCESS_ONLY:-} ]]; then
  $PY - "${ARGS[@]}" <<'PYEOF'
import sys
sys.argv[0] = "tools/demo/demo.py"
sys.path.insert(0, "tools/demo")
from demo import parse_args_to_cfg, run_preprocess
run_preprocess(parse_args_to_cfg())
PYEOF
  cd "$ROOT"
  PRE=outputs/gvhmr/$NAME/preprocess
  MID=$(( (END-START)*2/3 ))   # around the strike
  $FF -loglevel error -y -i $PRE/vitpose_video_overlay.mp4 \
    -vf "select='eq(n\,$((MID-12)))+eq(n\,$MID)+eq(n\,$((MID+8)))',scale=960:-1,tile=3x1" \
    -frames:v 1 $PRE/vitpose_midkick.jpg || true
  notify --title "Stage 1 preprocessing cached: $NAME" \
    "YOLO boxes (track $IDS), ViTPose 2D keypoints, ViT features, SimpleVO camera rotation. Full GVHMR waits on SMPL-X models. Image: ViTPose overlay mid-kick." \
    outputs/gvhmr/$NAME/preprocess/vitpose_midkick.jpg
  exit 0
fi
$PY tools/demo/demo.py "${ARGS[@]}"
cd "$ROOT"

R=$OUT/$NAME
notify --color green --title "✅ Stage 1 GVHMR done: $NAME" \
  "SMPL-X motion extracted ($((END-START+1)) frames @25 fps). Results: outputs/gvhmr/$NAME/hmr4d_results.pt. Video: in-camera overlay | world view." \
  "$R/${NAME}_3_incam_global_horiz.mp4"
