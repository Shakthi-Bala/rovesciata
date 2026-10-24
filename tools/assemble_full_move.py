"""Assemble the full move (docs/full_sequence.md) into one blender_render --actors scene.

Chain rollouts (slurm/full_move_chain.sbatch): Ronaldo's pass (eval_cross, all envs) -> Vazquez's
first-time shot on those passes (eval_cross --cross-file, all envs) -> Buffon's save on those shots
(eval_render_local --cross-file, one dumped env). Placement, all in the kicker's frame (the bicycle
-kick rollout, whose goal is *the* goal):

  Buffon      his task's goal (centre + into-the-net direction) onto the kicker's goal
  Vazquez     ball hand-off to Buffon (tools/handoff_xform.py), composed with Buffon's placement
  Ronaldo     ball hand-off to Vazquez, composed again (pass)
  Carvajal    the existing cross -> kick placement (outputs/eval/joint2/xform.json)
  Buffon      again, standing in his set position in goal through the cross and the kick (one pose)
  Zidane      on the touchline near halfway, facing the pitch, reacting as the ball goes in

Timeline (scene frames, 50 fps): pass from frame 1, then the shot and the save as the hand-offs
dictate; ~2 s after the save, Carvajal starts and the kicker follows him (k0 of the cross hand-off).
The ball shown is the sender's until the receiver's own ball is launched.

  python tools/assemble_full_move.py --chain outputs/eval/full_move --kick outputs/eval/joint2/kick \
      --cross outputs/eval/joint2/cross_env --cross-xform outputs/eval/joint2/xform.json \
      --zidane outputs/eval/zidane2_states --out outputs/eval/full_move/actors.json
"""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent


def yaw_R(yaw):
  c, s = math.cos(yaw), math.sin(yaw)
  return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def compose(A, B):
  """(A o B): first B (R, t), then A."""
  return np.asarray(A[0]) @ np.asarray(B[0]), np.asarray(A[0]) @ np.asarray(B[1]) + np.asarray(A[1])


def handoff(sender, sender_env, receiver, receiver_env, out):
  cmd = [sys.executable, str(TOOLS / "handoff_xform.py"), "--sender", str(sender), "--sender-env", str(sender_env),
         "--receiver", str(receiver), "--out", str(out)]
  if receiver_env is not None:
    cmd += ["--receiver-env", str(receiver_env)]
  subprocess.run(cmd, check=True)
  return json.loads(Path(out).read_text())


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--chain", type=Path, required=True)
  ap.add_argument("--kick", type=Path, required=True)
  ap.add_argument("--cross", type=Path, required=True)
  ap.add_argument("--cross-xform", type=Path, required=True)
  ap.add_argument("--zidane", type=Path, default=None)
  ap.add_argument("--zidane-pitch", type=float, nargs=2, default=(-45.0, -37.5),
                  help="Zidane's spot in the pitch frame (goal line x=0, field -x, touchlines y=+-34)")
  ap.add_argument("--after-save-s", type=float, default=2.0)
  ap.add_argument("--out", type=Path, required=True)
  a = ap.parse_args()
  C = a.chain
  sel = json.loads((C / "selection.json").read_text())
  pass_env, shot_env = sel["pass_env"], sel["shot_env"]

  # hand-offs: pass -> shot (receiver = one env of the shot's all-env dump), shot -> keeper (dumped env)
  X_ps = handoff(C / "pass", pass_env, C / "shot" / "states_all.npz", shot_env, C / "xform_pass_shot.json")
  X_sk = handoff(C / "shot", shot_env, C / "keeper_dump" / "states.npz", None, C / "xform_shot_keeper.json")

  K = np.load(a.kick / "states.npz")
  B = np.load(C / "keeper_dump" / "states.npz")
  dt = float(K["dt"])
  # Buffon's goal onto the kicker's goal
  gk, gb = np.asarray(K["goal_dir"], float), np.asarray(B["goal_dir"], float)
  Rg = yaw_R(math.atan2(gk[1], gk[0]) - math.atan2(gb[1], gb[0]))
  ck, cb = np.asarray(K["goal_center_m"], float), np.asarray(B["goal_center_m"], float)
  tg = ck - Rg @ cb
  tg[2] = 0.0
  G = (Rg, tg)
  shot_to_k = compose(G, (X_sk["R"], X_sk["t"]))
  pass_to_k = compose(shot_to_k, (X_ps["R"], X_ps["t"]))

  # timeline: pass frame 0 = scene frame 1
  s_pass = 0
  s_shot = s_pass + X_ps["k0"]
  s_keep = s_shot + X_sk["k0"]
  save_frame = int(round(float(B["t_contact"]) / dt))
  b_end = s_keep + save_frame + int(a.after_save_s / dt)
  CX = json.loads(a.cross_xform.read_text())
  c0 = b_end + 1
  k0 = c0 + int(CX["k0"])
  T_kick = len(K["qpos"])
  end = k0 + T_kick + 50
  # ball owners: the sender's ball until the receiver launches its own
  sw_shot = s_shot + int(math.ceil(X_ps["receiver_launch_frame"])) + 1
  sw_keep = s_keep + int(math.ceil(X_sk["receiver_launch_frame"])) + 1
  S_pass = np.load(C / "pass" / "states_all.npz")
  S_shot = np.load(C / "shot" / "states_all.npz")

  def actor(name, d, X, start, role=None, **kw):
    return {"name": name, "dir": str(d), "R": np.asarray(X[0]).tolist(), "t": np.asarray(X[1]).tolist(),
            "start": int(start), "role": role, **kw}

  face = int(round(float(sel.get("keeper_face_time_s", 2.3)) / dt))
  actors = [
    actor("ronaldo_pass", C / "pass_env" / "blender", pass_to_k, s_pass, "passer", ball=[1, sw_shot - 1],
          visible=[1, b_end], strike_frame=int(round(float(S_pass["t_strike"]) / dt))),
    actor("vazquez", C / "shot_env" / "blender", shot_to_k, s_shot, "shooter", ball=[sw_shot, sw_keep - 1],
          visible=[1, b_end], strike_frame=int(round(float(S_shot["t_strike"]) / dt))),
    actor("buffon", C / "keeper_dump" / "blender", G, s_keep, "keeper", ball=[sw_keep, b_end],
          visible=[1, b_end], save_frame=save_frame, material={"silver": "black"}),
    actor("buffon_set", C / "keeper_dump" / "blender", G, 0, None, ball=None, frames=[face, face],
          visible=[b_end + 1, end], material={"silver": "black"}),
    actor("carvajal", a.cross / "blender", (CX["R"], CX["t"]), c0, "crosser", ball=[c0 + 1, k0],
          strike_frame=int(CX["partner_strike_frame"])),
  ]

  if a.zidane:
    Z = np.load(a.zidane / "states.npz")
    qz = Z["qpos"][0]
    w, x, y, z = qz[3:7]
    fz = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))  # Zidane's heading at frame 0
    lat = np.array([-gk[1], gk[0], 0.0])  # pitch +y in the kicker's sim frame
    px, py = a.zidane_pitch
    spot = ck + px * np.array([gk[0], gk[1], 0.0]) + py * lat  # pitch -> sim (goal frame, field toward -x)
    toward = lat if py < 0 else -lat  # facing the pitch
    Rz = yaw_R(math.atan2(toward[1], toward[0]) - fz)
    root0 = np.array([qz[0], qz[1], 0.0]) - np.asarray(Z["env_origin"], float) * np.array([1, 1, 0])
    tz = spot - Rz @ root0
    # ball over the goal line in the kick rollout -> his hand goes to his head ~1.2 s into his motion
    ball = K["qpos"][:, 36:39] - K["env_origin"]
    past = (ball[:, :2] - ck[:2]) @ gk[:2]
    t_str = int(round(float(K["t_contact"]) / dt))
    over = np.nonzero(past > 0.11)[0]
    goal_f = int(over[over > t_str][0]) if len(over[over > t_str]) else t_str + 50
    actors.append(actor("zidane", a.zidane / "blender", (Rz, tz), k0 + goal_f - int(1.0 / dt), "zidane", ball=None))

  out = {"kicker_k0": k0, "build_up_end": b_end, "actors": actors,
         "chain": {"pass_env": pass_env, "shot_env": shot_env, "keeper_env": sel["keeper_env"],
                   "handoff_gaps_m": [X_ps["ball_gap_m"], X_sk["ball_gap_m"]]}}
  a.out.write_text(json.dumps(out, indent=1))
  print(f"[assemble] pass@1, shot@{s_shot + 1}, keeper@{s_keep + 1} (save {s_keep + save_frame + 1}), "
        f"build-up ends {b_end}; Carvajal@{c0 + 1}, kicker@{k0 + 1}; ball gaps {X_ps['ball_gap_m']:.3f} / "
        f"{X_sk['ball_gap_m']:.3f} m -> {a.out}")


if __name__ == "__main__":
  main()
