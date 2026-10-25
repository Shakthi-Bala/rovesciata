"""Poses for the humanoid crowd (G1 spectators, tools/blender_stadium.py): seated, standing, one
clap cycle and hands on the head, taken from Zidane's reaction rollout (the policy's own clapping)
plus a seated pose built from his relaxed stand. Every pose: root at the origin, facing -y (the
stand meshes face the pitch along -y), lowest point on the floor (z = 0) - or, seated, the pelvis on
a 0.45 m seat with the feet on the floor below it.

  third_party/mjlab/.venv/bin/python tools/make_crowd_poses.py --rollout outputs/eval/zidane2_states \
      --out outputs/crowd && env -u MUJOCO_GL third_party/mjlab/.venv/bin/python tools/export_blender_scene.py outputs/crowd

Writes <out>/states.npz + model.mjb (for export_blender_scene.py) and <out>/poses.json: frame index
of each pose ("seated", "standing", "head", "clap": [frames of one cycle]).
"""

import argparse
import json
import math
import shutil
from pathlib import Path

import mujoco
import numpy as np


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--rollout", type=Path, required=True, help="eval_render_local --dump-states dir (Zidane)")
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--seat-z", type=float, default=0.45)
  ap.add_argument("--clap-frames", type=int, default=8, help="poses per clap cycle (~2.5 claps/s at 20 fps)")
  a = ap.parse_args()
  a.out.mkdir(parents=True, exist_ok=True)
  m = mujoco.MjModel.from_binary_path(str(a.rollout / "model.mjb"))
  d = mujoco.MjData(m)
  st = np.load(a.rollout / "states.npz")
  Q = st["qpos"].copy()
  Q[:, :3] -= st["env_origin"]
  jid = {m.joint(i).name.split("/")[-1]: m.jnt_qposadr[i] for i in range(m.njnt)}
  body = {m.body(i).name.split("/")[-1]: i for i in range(m.nbody)}

  def fk(q):
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)

  def lowest(q):  # sole height ~ ankle link - 5 cm
    fk(q)
    return min(d.xpos[body[b]][2] for b in ("left_ankle_roll_link", "right_ankle_roll_link")) - 0.05

  def face(q):  # root at the origin, yaw -> facing -y, roll/pitch kept
    q = q.copy()
    w, x, y, z = q[3:7]
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    dz = -math.pi / 2 - yaw
    rq = np.array([math.cos(dz / 2), 0.0, 0.0, math.sin(dz / 2)])
    out = np.empty(4)
    mujoco.mju_mulQuat(out, rq, q[3:7])
    q[3:7] = out
    q[:2] = 0.0
    q[2] -= lowest(q)
    return q

  # hands: clap = hands closest, head = a hand highest above the head
  hand = ("left_wrist_yaw_link", "right_wrist_yaw_link")
  gap, top = [], []
  for q in Q:
    fk(q)
    gap.append(np.linalg.norm(d.xpos[body[hand[0]]] - d.xpos[body[hand[1]]]))
    top.append(max(d.xpos[body[h]][2] for h in hand) - d.xpos[body["torso_link"]][2])
  gap, top = np.array(gap), np.array(top)
  T = len(Q)
  late = np.arange(T) > T // 2  # the applause is in the second half of the reaction
  c = int(np.argmin(np.where(late, gap, np.inf)))
  # the policy claps once, slowly (gap 0.45 -> 0.13 -> 0.37 m over ~2 s): a rhythmic cycle for the
  # crowd interpolates the arm joints between its hands-together and hands-apart poses
  after = np.arange(T) > c
  o = int(np.argmax(np.where(after & (np.arange(T) < c + 120), gap, -np.inf)))
  arms = [jid[f"{s}_{n}_joint"] for s in ("left", "right")
          for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
  cyc = []
  for k in range(a.clap_frames):
    u = 0.5 - 0.5 * math.cos(2 * math.pi * k / a.clap_frames)  # 0 together -> 1 apart -> 0
    q = Q[c].copy()
    q[arms] = (1 - u) * Q[c][arms] + u * Q[o][arms]
    cyc.append(q)
  clap = [c, o]
  head = int(np.argmax(np.where(~late, top, -np.inf)))
  standing = 0

  seated = Q[0].copy()
  for s in ("left", "right"):
    seated[jid[f"{s}_hip_pitch_joint"]] = -1.55
    seated[jid[f"{s}_knee_joint"]] = 1.55
    seated[jid[f"{s}_ankle_pitch_joint"]] = 0.0
    seated[jid[f"{s}_shoulder_pitch_joint"]] = -0.35
    seated[jid[f"{s}_elbow_joint"]] = 1.05
  seated = face(seated)
  fk(seated)
  seated[2] += a.seat_z - d.xpos[body["pelvis"]][2] + 0.05  # pelvis just above the seat
  fk(seated)
  feet = min(d.xpos[body[b]][2] for b in ("left_ankle_roll_link", "right_ankle_roll_link")) - 0.05
  frames = [seated] + [face(Q[i]) for i in [standing, head]] + [face(q) for q in cyc]
  names = {"seated": 0, "standing": 1, "head": 2, "clap": list(range(3, 3 + len(cyc)))}
  np.savez(a.out / "states.npz", qpos=np.array(frames), dt=float(st["dt"]), env_origin=np.zeros(3))
  shutil.copy(a.rollout / "model.mjb", a.out / "model.mjb")
  (a.out / "poses.json").write_text(json.dumps({**names, "source_frames": {"head": head, "clap": clap},
                                                "clap_gap_m": [float(gap[i]) for i in clap]}, indent=1))
  print(f"[crowd] clap cycle: together frame {c} (gap {gap[c]:.2f} m) <-> apart frame {o} ({gap[o]:.2f} m), "
        f"hands-on-head frame {head}, seated: soles at z {feet:.2f} (seat {a.seat_z} m)")


if __name__ == "__main__":
  main()
