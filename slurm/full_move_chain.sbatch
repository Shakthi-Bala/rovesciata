#!/bin/bash
# The build-up chain, evaluated as one: Ronaldo's pass -> Vazquez's shot on the recorded passes ->
# Buffon's save on the recorded shots; pick a saved shot, trace it back, dump + export every robot,
# and assemble the full-move scene (tools/assemble_full_move.py) for blender_render --actors.
#   CKPT_PASS=... CKPT_SHOT=... CKPT_KEEPER=... [OUT=outputs/eval/full_move N=256] sbatch slurm/full_move_chain.sbatch
#SBATCH -J full_move
#SBATCH -p short
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH -t 01:30:00
#SBATCH -o logs/slurm/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source slurm/env_mjlab.sh
OUT=${OUT:-outputs/eval/full_move}
N=${N:-256}
PY=third_party/mjlab/.venv/bin/python
mkdir -p "$OUT"

# 1. the chain over N envs
$MJPY tools/eval_cross.py --task G1-Pass-Ball-Flat --checkpoint-file "${CKPT_PASS:?}" \
  --motion-file data/motions/ronaldo_pass.npz --num-envs "$N" --seed 11 --dump-states --out "$OUT/pass"
$MJPY tools/eval_cross.py --task G1-Shot-FirstTime-Flat --checkpoint-file "${CKPT_SHOT:?}" \
  --motion-file data/motions/vazquez_shot.npz --num-envs "$N" --seed 11 --dump-states \
  --cross-file "$OUT/pass/crosses.npz" --out "$OUT/shot"
KEEP=(--task "${KEEPER_TASK:-G1-Keeper-Save-Loose-Fall-Flat}" --checkpoint-file "${CKPT_KEEPER:?}" --motion-file data/motions/buffon_save.npz
      --cross-file "$OUT/shot/crosses.npz" --single-kick --flight-time-s 1.5 --seed 11)
$MJPY tools/eval_render_local.py "${KEEP[@]}" --num-envs "$N" --no-video --output-dir "$OUT/keeper"

# 2. a save, traced back: keeper env i got shot row i % N_shot (shot env_ids[row]), which got pass row
#    shot_env % N_pass (pass env_ids[row])
$PY - "$OUT" <<'PYEOF'
import json, sys
from pathlib import Path
import numpy as np
out = Path(sys.argv[1])
m = json.loads((out / "keeper" / "metrics.json").read_text())
saved = m.get("saved_envs", [])
if not saved:
  raise SystemExit(f"no saved shot (save rate {m.get('save_rate')})")
sc, pc = np.load(out / "shot" / "crosses.npz"), np.load(out / "pass" / "crosses.npz")
k = int(saved[0])
shot_env = int(sc["env_ids"][k % len(sc["env_ids"])])
pass_env = int(pc["env_ids"][shot_env % len(pc["env_ids"])])
sel = {"keeper_env": k, "shot_env": shot_env, "pass_env": pass_env, "save_rate": m["save_rate"]}
(out / "selection.json").write_text(json.dumps(sel, indent=1))
print("[full_move] selected", sel)
PYEOF
KEEPER_ENV=$($PY -c "import json;print(json.load(open('$OUT/selection.json'))['keeper_env'])")
$MJPY tools/eval_render_local.py "${KEEP[@]}" --num-envs "$N" --render-env "$KEEPER_ENV" --extra-envs 0 \
  --dump-states --output-dir "$OUT/keeper_dump"

# 3. one env each -> Blender scenes, then the scene description
SEL=$OUT/selection.json
$PY tools/extract_env.py "$OUT/pass" "$($PY -c "import json;print(json.load(open('$SEL'))['pass_env'])")" --out "$OUT/pass_env"
$PY tools/extract_env.py "$OUT/shot" "$($PY -c "import json;print(json.load(open('$SEL'))['shot_env'])")" --out "$OUT/shot_env"
for d in pass_env shot_env keeper_dump; do env -u MUJOCO_GL $PY tools/export_blender_scene.py "$OUT/$d"; done
[[ -d outputs/eval/zidane2_states/blender ]] || env -u MUJOCO_GL $PY tools/export_blender_scene.py outputs/eval/zidane2_states
$PY tools/assemble_full_move.py --chain "$OUT" --kick outputs/eval/joint2/kick --cross outputs/eval/joint2/cross_env \
  --cross-xform outputs/eval/joint2/xform.json --zidane outputs/eval/zidane2_states --out "$OUT/actors.json"
python3 tools/notify.py --title "Full move chain evaluated" --color green \
  "$(cat $OUT/selection.json | tr -d '\n') | keeper save rate, pass/shot/keeper metrics in $OUT" "$OUT/keeper_dump/rollout.mp4" || true
