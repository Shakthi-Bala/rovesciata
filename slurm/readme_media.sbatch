#!/bin/bash
# README media from a finished full-move render (encodes run here, not on the login node):
# docs/media/full_move.mp4 (540p, < 10 MB for Discord), full_move_live.gif (the live take),
# ovation.gif (the crowd), then posts the video to Discord.
#   NAME=full_move5 sbatch --dependency=afterok:<render job> slurm/readme_media.sbatch
#SBATCH -J readme_media
#SBATCH -p short
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH -o logs/slurm/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
FF=${FF:-$HOME/miniconda3/envs/cv/bin/ffmpeg}
R=outputs/blender/${NAME:?}
SRC=$R/${NAME}_720p.mp4
# shot timings (50 fps) from the render's cut list
read LIVE_S OV_START OV_LEN < <(python3 -c "
import json; c = json.load(open('$R/shots.json')); by = {s['shot']: s for s in c}
live = by['live']; ov = by.get('ovation', live)
print(live['frames'] / 50.0, (ov['first_frame'] - 1) / 50.0, min(ov['frames'], 170) / 50.0)")
$FF -v error -y -i "$R/$NAME.mp4" -vf scale=960:-2 -c:v libx264 -preset slow -b:v 1200k -maxrate 1400k -bufsize 2800k \
  -pix_fmt yuv420p -an docs/media/full_move.mp4
GIF="split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
# the README's top GIF: from the 1080p master, 800 px, 15 fps, 256 colours, ordered dither (~20 MB for the
# 6.3 s live take; error-diffusion dithering came out at 21-30 MB at 800-960 px)
$FF -v error -y -t "$LIVE_S" -i "$R/$NAME.mp4" -vf "fps=15,scale=800:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=256:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle" docs/media/full_move_live.gif
$FF -v error -y -ss "$OV_START" -t "$OV_LEN" -i "$SRC" -vf "fps=12,scale=560:-1:flags=lanczos,$GIF" docs/media/ovation.gif
ls -la docs/media/full_move.mp4 docs/media/full_move_live.gif docs/media/ovation.gif
python3 tools/notify.py --title "Full move, re-cut ($NAME)" --color green \
  "Re-cut: the live wide take ends before the robots switch (Buffon's dive -> standing in goal, the kicker's run-up); close-ups of Carvajal's cross and of Cristiano's overhead kick carry it, plus the low pitch-side slow-motion close-up among the replays." \
  docs/media/full_move.mp4 || true
