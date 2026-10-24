#!/bin/bash
# YOLOv8 + ByteTrack detection for clips (tools/select_track.py detect) -> outputs/track/<clip>/
#   CLIPS="clip1 clip2" sbatch slurm/detect_tracks.sbatch
#SBATCH -J detect
#SBATCH -p short
#SBATCH -c 8
#SBATCH --gres=gpu:L40S:1
#SBATCH --mem=32G
#SBATCH -t 00:40:00
#SBATCH -o logs/slurm/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
for c in ${CLIPS:?}; do
  /scratch/$USER/envs/gvhmr/bin/python tools/select_track.py detect --video data/clips/$c.mp4 --out outputs/track/$c
done
