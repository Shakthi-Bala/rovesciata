#!/bin/bash
# The whole move as one chain: (recorded) pass -> shot -> Buffon's save parried out (record_parries)
# -> Carvajal's cross of that ball (G1-Cross-Receive-Flat, parry i -> env i) -> Ronaldo's kick on those
# crosses. Scoring kicks are traced back; the 4 whose parry came closest to Carvajal are dumped and
# tools/assemble_full_chain.py keeps the one whose Buffon's goal lands closest to the real goal.
#   CKPT_KEEPER=... CKPT_CARV=... [CKPT_KICK=ball19 OUT=outputs/eval/full_move2 N=512] sbatch slurm/full_move_chain2.sbatch
#SBATCH -J full_move2
#SBATCH -p short
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH -o logs/slurm/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source slurm/env_mjlab.sh
OUT=${OUT:-outputs/eval/full_move2}
N=${N:-512}
PASS=${PASS:-outputs/eval/full_move/pass}   # pass + shot rollouts of the first chain (same policies)
SHOT=${SHOT:-outputs/eval/full_move/shot}
CKPT_KICK=${CKPT_KICK:-logs/rsl_rl/g1_kick_ball/*_ball22_left}  # ball19 (front-right crosses) with KICK_TASK=G1-Kick-Ball-Carvajal-Flat
PY=third_party/mjlab/.venv/bin/python
mkdir -p "$OUT"
latest() {  # a checkpoint file, or a run dir/glob -> its last model_*.pt
  local d; d=$(ls -d $1 2>/dev/null | tail -1)
  if [[ -d $d ]]; then echo "$d/$(ls "$d" | grep '^model_' | sort -t_ -k2 -n | tail -1)"; else echo "$1"; fi
}

$MJPY tools/record_parries.py --task "${KEEPER_TASK:-G1-Keeper-Parry-R-Flat}" --checkpoint-file "$(latest "${CKPT_KEEPER:?}")" --cross-file "$SHOT/crosses.npz" \
  --num-envs "$N" --seed 11 --dump-states --out "$OUT/keeper" ${REC_ARGS:-}
$MJPY tools/eval_cross.py --task "${CARV_TASK:-G1-Cross-Receive-R-Flat}" --checkpoint-file "$(latest "${CKPT_CARV:?}")" \
  --motion-file data/motions/cross_carvajal_full.npz --num-envs "$N" --seed 11 --dump-states \
  --cmd parry_file=$OUT/keeper/parries.npz --cmd parry_sequential=true --out "$OUT/carvajal"
KICK=(--task "${KICK_TASK:-G1-Kick-Ball-Carvajal-Left-Flat}" --checkpoint-file "$(latest "$CKPT_KICK")" --motion-file data/motions/kick_celebration_hips.npz
      --cross-file "$OUT/carvajal/crosses.npz" --single-kick --flight-time-s 2 --seed 7 --num-envs "$N")
$MJPY tools/eval_render_local.py "${KICK[@]}" --no-video --output-dir "$OUT/kick"

$PY - "$OUT" "$PASS" "$SHOT" <<'PYEOF'
import json, sys
from pathlib import Path
import numpy as np
out, pas, sho = (Path(p) for p in sys.argv[1:4])
m = json.loads((out / "kick" / "metrics.json").read_text())
cc = np.load(out / "carvajal" / "crosses.npz")["env_ids"]
pr = np.load(out / "keeper" / "parries.npz")
sc = np.load(sho / "crosses.npz")["env_ids"]
pc = np.load(pas / "crosses.npz")["env_ids"]
cands = []
for k in m.get("scoring_envs", []):
  carv = int(cc[k % len(cc)])
  p = carv % len(pr["env_ids"])
  keeper = int(pr["env_ids"][p])
  shot = int(sc[keeper % len(sc)])
  cands.append({"kick_env": int(k), "carv_env": carv, "parry": p, "keeper_env": keeper, "shot_env": shot,
                "pass_env": int(pc[shot % len(pc)]), "parry_err_m": float(pr["arrive_err"][p])})
cands.sort(key=lambda c: c["parry_err_m"])
(out / "candidates.json").write_text(json.dumps(cands[:4], indent=1))
print(f"[full_move2] goals {m.get('goal_rate')}, {len(cands)} scoring chains; best parry errors",
      [round(c["parry_err_m"], 2) for c in cands[:4]])
if not cands:
  raise SystemExit("no scoring chain")
PYEOF
for k in $($PY -c "import json;print(' '.join(str(c['kick_env']) for c in json.load(open('$OUT/candidates.json'))))"); do
  $MJPY tools/eval_render_local.py "${KICK[@]}" --render-env "$k" --extra-envs 0 --dump-states --no-video --output-dir "$OUT/kick_$k"
done
$PY tools/assemble_full_chain.py --chain "$OUT" --pass-dir "$PASS" --shot-dir "$SHOT" --zidane outputs/eval/zidane2_states \
  --out "$OUT/actors.json"
# export the chosen chain's robots (the scene file points at these dirs)
read PE SE KE CE KK < <($PY -c "import json;c=json.load(open('$OUT/actors.json'))['chain'];print(c['pass_env'],c['shot_env'],c['keeper_env'],c['carv_env'],c['kick_env'])")
$PY tools/extract_env.py "$PASS" "$PE" --out "$OUT/pass_env"
$PY tools/extract_env.py "$SHOT" "$SE" --out "$OUT/shot_env"
$PY tools/extract_env.py "$OUT/keeper" "$KE" --out "$OUT/keeper_env"
$PY tools/extract_env.py "$OUT/carvajal" "$CE" --out "$OUT/carvajal_env"
for d in pass_env shot_env keeper_env carvajal_env kick_$KK; do env -u MUJOCO_GL $PY tools/export_blender_scene.py "$OUT/$d"; done
python3 tools/notify.py --title "Full move chain (continuous) evaluated" --color green \
  "$($PY -c "import json;c=json.load(open('$OUT/actors.json'))['chain'];print({k: (round(v,2) if isinstance(v,float) else v) for k,v in c.items()})")" || true
