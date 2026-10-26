"""Where Carvajal stands in the kicker's goal (pitch) frame, and where Buffon's parry must go.

Given a crosser rollout (eval_cross --dump-states) and the kicker's rollout on those crosses
(eval_render_local --cross-file ... --dump-states, one env), places Carvajal by the cross hand-off
(tools/handoff_xform.py) and prints, in the pitch frame (goal line x = 0, field x < 0, y to the
attacker's left): his ball at the strike (= the parry target), his heading, and the direction a
ball rolling from Buffon's save point arrives from, as KickBall's cross_from_deg (degrees from his
forward toward his right) - the settings for G1-Keeper-Parry and G1-Cross-Receive.

  third_party/mjlab/.venv/bin/python tools/carvajal_spot.py --cross outputs/eval/<crosses> --cross-env 7 \
      --kick outputs/eval/<kick>          (needs mujoco: the torso heading comes from forward kinematics)
"""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--cross", type=Path, required=True)
  ap.add_argument("--cross-env", type=int, required=True)
  ap.add_argument("--kick", type=Path, required=True)
  ap.add_argument("--save", type=float, nargs=2, default=(-2.3, -0.4), help="Buffon's save point (pitch)")
  ap.add_argument("--out", type=Path, default=None)
  a = ap.parse_args()
  xf = a.kick / "xform_cross.json"
  subprocess.run([sys.executable, str(Path(__file__).parent / "handoff_xform.py"), "--sender", str(a.cross),
                  "--sender-env", str(a.cross_env), "--receiver", str(a.kick / "states.npz"), "--out", str(xf)], check=True)
  X = json.loads(xf.read_text())
  R, t = np.array(X["R"]), np.array(X["t"])
  K = np.load(a.kick / "states.npz")
  gc, gd = np.array(K["goal_center_m"], float), np.array(K["goal_dir"], float)
  gd[2] = 0
  gd /= np.linalg.norm(gd)
  lat = np.array([-gd[1], gd[0], 0.0])
  S = np.load(a.cross / "states_all.npz")
  e, ks = a.cross_env, int(X["sender_strike_frame"])
  q = S["qpos"][ks, e]
  # heading = the TORSO's (ReceiveCrossCommand measures the arrival angle from the reference anchor,
  # the torso): at the strike Carvajal's torso is turned ~49 deg from his pelvis
  import mujoco

  m = mujoco.MjModel.from_binary_path(str(a.cross / "model.mjb"))
  dm = mujoco.MjData(m)
  dm.qpos[:] = q
  mujoco.mj_kinematics(m, dm)
  torso = next(i for i in range(m.nbody) if m.body(i).name.endswith("torso_link"))
  f_local = dm.xmat[torso].reshape(3, 3)[:, 0].copy()
  f_local[2] = 0.0
  f = R @ f_local
  f /= np.linalg.norm(f)
  fp = np.array([f @ gd, f @ lat])
  ball = R @ (q[36:39] - S["env_origins"][e]) + t
  bp = np.array([(ball - gc) @ gd, (ball - gc) @ lat])
  travel = bp - np.array(a.save)
  dist = float(np.linalg.norm(travel))
  travel /= dist
  orig = -travel
  right = np.array([fp[1], -fp[0]])
  ang = math.degrees(math.atan2(orig @ right, orig @ fp))
  res = {"carvajal_spot_pitch": [round(float(v), 2) for v in bp], "heading_pitch": [round(float(v), 3) for v in fp],
         "save_to_spot_m": round(dist, 2), "parry_arrives_from_deg": round(ang, 1)}
  print(json.dumps(res))
  if a.out:
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
  main()
