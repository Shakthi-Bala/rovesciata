"""Ronaldo's post-goal stance as a held G1 pose: standing tall, both hands on the hips, elbows out.

Legs (and root height) come from a standing frame of an existing motion; the two arms are
solved with IK on GMR's G1 model so each hand rests on the side of the pelvis with the elbow
pointing outward and slightly back. Writes N identical frames (Unitree CSV: xyz, quat xyzw,
29 joints) for tools/stitch_celebration.py to append as the final segment.

  python tools/make_hands_on_hips.py --stand-csv data/lafan1_g1/fallAndGetUp1_subject1.csv \
      --stand-frame 3012 --seconds 3 --fps 30 --out data/retarget/hands_on_hips_30fps.csv
"""

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "third_party" / "GMR"))
from general_motion_retargeting.params import ROBOT_XML_DICT  # noqa: E402

ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--stand-csv", required=True)
  ap.add_argument("--stand-frame", type=int, required=True)
  ap.add_argument("--seconds", type=float, default=3.0)
  ap.add_argument("--fps", type=float, default=30.0)
  ap.add_argument("--chest-out", type=float, default=0.08, help="waist pitch (rad, negative = lean back)")
  ap.add_argument("--out", required=True)
  a = ap.parse_args()

  m = mujoco.MjModel.from_xml_path(str(ROBOT_XML_DICT["unitree_g1"]))
  d = mujoco.MjData(m)
  row = np.loadtxt(a.stand_csv, delimiter=",")[a.stand_frame]
  q = np.zeros(m.nq)
  q[:3] = [0.0, 0.0, row[2]]
  q[3:7] = [1, 0, 0, 0]  # upright, facing +x (the stitcher rotates it into place)
  q[7:] = row[7:]
  jid = {m.joint(i).name: m.jnt_qposadr[i] for i in range(1, m.njnt)}
  for side in ("left", "right"):
    for n in ARM:
      q[jid[f"{side}_{n}_joint"]] = 0.0
  for n in ("waist_yaw", "waist_roll"):
    q[jid[f"{n}_joint"]] = 0.0
  q[jid["waist_pitch_joint"]] = -abs(a.chest_out)

  def body(name):
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)

  for side, s in (("left", 1.0), ("right", -1.0)):
    idx = [jid[f"{side}_{n}_joint"] for n in ARM]
    jnt = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{n}_joint") for n in ARM]
    lo, hi = m.jnt_range[jnt, 0], m.jnt_range[jnt, 1]
    hand, elbow = body(f"{side}_rubber_hand"), body(f"{side}_elbow_link")
    pelvis = body("pelvis")

    def resid(x):
      q[idx] = x
      d.qpos[:] = q
      mujoco.mj_kinematics(m, d)
      R = d.xmat[pelvis].reshape(3, 3)
      ph = R.T @ (d.xpos[hand] - d.xpos[pelvis])
      pe = R.T @ (d.xpos[elbow] - d.xpos[pelvis])
      return np.concatenate([
        4.0 * (ph - np.array([0.01, s * 0.155, 0.10])),  # hand on the side of the hip
        1.5 * (pe - np.array([-0.06, s * 0.33, 0.27])),  # elbow out to the side, a bit back
        0.05 * x,  # mild preference for small angles (wrists)
      ])

    x0 = np.clip(np.array([0.2, s * 0.6, 0.0, 1.2, 0.0, 0.0, 0.0]), lo + 1e-3, hi - 1e-3)
    sol = least_squares(resid, x0, bounds=(lo, hi))
    q[idx] = sol.x
    r = resid(sol.x)
    print(f"[hips] {side}: hand err {np.linalg.norm(r[:3]) / 4 * 100:.1f} cm, elbow err "
          f"{np.linalg.norm(r[3:6]) / 1.5 * 100:.1f} cm, joints {np.round(sol.x, 2).tolist()}")

  n = int(round(a.seconds * a.fps))
  csv = np.tile(np.concatenate([q[:3], q[[4, 5, 6, 3]], q[7:]]), (n, 1))
  np.savetxt(a.out, csv, delimiter=",", fmt="%.6f")
  print(f"[hips] wrote {a.out}: {n} frames @ {a.fps} fps")


if __name__ == "__main__":
  main()
