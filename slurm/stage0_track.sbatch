#!/bin/bash
# Stage 0/2: train a BeyondMimic-style whole-body tracking policy for G1 in mjlab
# (MuJoCo Warp) on one retargeted motion CSV, then evaluate + render it headlessly.
#
#   sbatch slurm/stage0_track.sbatch                                   # LAFAN1 dance (default)
#   MOTION=jumps1_subject1 sbatch slurm/stage0_track.sbatch
#   CSV=data/retarget/ronaldo_kick.csv MOTION=ronaldo_kick sbatch slurm/stage0_track.sbatch
#   ITERS=50 sbatch slurm/stage0_track.sbatch                          # smoke test
#   RUN_DIR=logs/rsl_rl/$EXP/<run> sbatch slurm/stage0_track.sbatch   # eval only
#   RESUME_RUN=<run dir name> RESUME_CKPT=model_9999.pt ...   # fine-tune from a checkpoint
#                                                            # (ITERS = additional iterations)
#
#SBATCH -J s0_track
#SBATCH -p short
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH -t 23:00:00
#SBATCH -o logs/slurm/%x_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

MOTION=${MOTION:-dance1_subject2}
CSV=${CSV:-data/lafan1_g1/${MOTION}.csv}
CSV_FPS=${CSV_FPS:-30}
ITERS=${ITERS:-10000}
NUM_ENVS=${NUM_ENVS:-4096}
TASK=${TASK:-Mjlab-Tracking-Flat-Unitree-G1}   # Stage 3: TASK=G1-Kick-Ball-Flat EXP=g1_kick_ball
EXP=${EXP:-g1_tracking}
NPZ=data/motions/${MOTION}.npz
RUN_NAME=${RUN_NAME:-${MOTION}_it${ITERS}}

source slurm/env_mjlab.sh
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "GPU: $GPU"
notify() { python3 tools/notify.py "$@" || true; }
LOG=logs/slurm/${SLURM_JOB_NAME:-s0}_${SLURM_JOB_ID:-x}.out
trap 'notify --color red --title "❌ Stage ${STAGE:-0} job failed: $RUN_NAME" "Line $LINENO. Last log lines:
\`\`\`
$(grep -vE "Processing frames|it/s" "$LOG" 2>/dev/null | tail -6 | cut -c1-180)
\`\`\`"' ERR

export LP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}   # OSMesa llvmpipe threads
if [[ ! -f $NPZ || $CSV -nt $NPZ ]]; then
  # OSMesa renders ~4 frames/s: only preview short motions (the kick), not 2-min LAFAN clips
  RENDER=(); (( $(wc -l < "$CSV") <= 1500 )) && RENDER=(--render)
  $MJPY tools/csv_to_npz_local.py --input-file "$CSV" --output-file "$NPZ" \
    --input-fps "$CSV_FPS" "${RENDER[@]}"
fi

if [[ -z ${RUN_DIR:-} ]]; then
notify --title "▶️ Stage ${STAGE:-0} training started: $RUN_NAME" "motion=$MOTION, iters=$ITERS, envs=$NUM_ENVS, GPU=$GPU"
# hourly progress curves to Discord while training runs
(
  sleep 600
  while true; do
    RD=$(ls -dt logs/rsl_rl/$EXP/*_"$RUN_NAME" 2>/dev/null | head -1)
    if [[ -n $RD ]]; then
      third_party/mjlab/.venv/bin/python tools/plot_training.py --run-dir "$RD" --out "$RD/progress.png" >/dev/null 2>&1 \
        && notify --color grey --title "📈 $RUN_NAME progress" "$(date +%H:%M) · checkpoints: $(ls "$RD"/model_*.pt 2>/dev/null | wc -l)" "$RD/progress.png"
    fi
    sleep ${PROGRESS_EVERY:-3600}
  done
) &
PROGRESS_PID=$!
$MJPY -m mjlab.scripts.train $TASK \
  --env.commands.motion.motion-file "$NPZ" \
  --env.scene.num-envs "$NUM_ENVS" \
  --agent.max-iterations "$ITERS" \
  --agent.logger tensorboard \
  --agent.run-name "$RUN_NAME" \
  --log-root logs/rsl_rl \
  ${RESUME_RUN:+--agent.resume True --agent.load-run "$RESUME_RUN" --agent.load-checkpoint "${RESUME_CKPT:-model_.*.pt}"}

kill $PROGRESS_PID 2>/dev/null || true
RUN_DIR=$(ls -dt logs/rsl_rl/$EXP/*_"$RUN_NAME" | head -1)
fi
CKPT=$(ls "$RUN_DIR"/model_*.pt | sort -t_ -k2 -n | tail -1)
echo "[stage0] run dir: $RUN_DIR  checkpoint: $CKPT"

$MJPY tools/eval_render_local.py --task "$TASK" --checkpoint-file "$CKPT" --motion-file "$NPZ" \
  --output-dir "outputs/eval/$(basename "$RUN_DIR")"

EVAL=outputs/eval/$(basename "$RUN_DIR")
if [[ $TASK == G1-Kick-Ball-Flat ]]; then  # goals need one kick per episode (ball flies to goal)
  $MJPY tools/eval_render_local.py --task "$TASK" --checkpoint-file "$CKPT" --motion-file "$NPZ" \
    --output-dir "${EVAL}_single_kick" --single-kick --cam-distance 6 --cam-elevation -14
  GOALS=$(python3 -c "import json;m=json.load(open('${EVAL}_single_kick/metrics.json'));print(f\"goals {m['goal_rate']:.1%} · on target {m['on_target_rate']:.1%} · strikes {m['kick_contact_rate']:.1%} · shot speed {m['ball_goal_speed_max_mean']:.2f} m/s\")")
  notify --color green --title "🥅 Single-kick goal eval: $RUN_NAME" "$GOALS" "${EVAL}_single_kick/rollout.mp4"
fi
third_party/mjlab/.venv/bin/python tools/plot_training.py --run-dir "$RUN_DIR" --out "$EVAL/training_curves.png"
notify --color green --title "✅ Stage ${STAGE:-0} done: $RUN_NAME" "$(python3 -c "import json;m=json.load(open('$EVAL/metrics.json'));print('\n'.join(f'{k}: {v:.4g}' if isinstance(v,float) else f'{k}: {v}' for k,v in m.items()))")" \
  "$EVAL/training_curves.png" "$EVAL/rollout.mp4"
