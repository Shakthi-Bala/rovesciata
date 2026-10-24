"""Upper-body gesture retargeting for waist-up footage (Zidane on the touchline).

GMR matches limb *orientations*, and the G1's arms are shorter than a human's, so contact
gestures were lost: Zidane's hand on his head stayed ~0.37 m from the G1's head, a clap never
brought the hands together. And with the legs out of frame GVHMR invents them (the root floated
up to 1.33 m). This post-process:
  * hand targets: each SMPL-X hand (wrist + 40 % of the forearm beyond it ~ palm) relative to the
    same-side shoulder, expressed in the human torso frame (forward/left/up from pelvis, neck and
    shoulders), scaled by G1/human arm length, placed at the G1 shoulder in the G1 torso frame;
  * arm IK on GMR's G1 model (7 joints per arm, joint limits, stays close to GMR's solution and to
    the previous frame for smoothness);
  * legs + pelvis from a real standing frame (LAFAN1), root yaw fixed, waist/head from GMR.

  python tools/upper_body_ik.py --gvhmr-pred outputs/gvhmr/<clip>/hmr4d_results.pt \
      --csv data/retarget/<clip>.csv --stand-csv data/lafan1_g1/fallAndGetUp1_subject1.csv \
      --stand-frame 30 --out data/retarget/<clip>_ik.csv
"""

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "third_party" / "GMR"))
from general_motion_retargeting.params import ROBOT_XML_DICT  # noqa: E402
from general_motion_retargeting.utils.smpl import load_gvhmr_pred_file  # noqa: E402

ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
# SMPL-X joints: 0 pelvis, 12 neck, 16/17 L/R shoulder, 18/19 elbow, 20/21 wrist
SH, EL, WR = {"left": 16, "right": 17}, {"left": 18, "right": 19}, {"left": 20, "right": 21}


def torso_frame(p_pelvis, p_neck, p_lsh, p_rsh):
  up = p_neck - p_pelvis
  up /= np.linalg.norm(up)
  left = p_lsh - p_rsh
  left -= (left @ up) * up
  left /= np.linalg.norm(left)
  fwd = np.cross(left, up)
  return np.stack([fwd, left, up], axis=1)  # columns = torso axes in world


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--gvhmr-pred", required=True)
  ap.add_argument("--csv", required=True, help="GMR retarget of the same clip (Unitree CSV)")
  ap.add_argument("--stand-csv", required=True)
  ap.add_argument("--stand-frame", type=int, required=True)
  ap.add_argument("--palm", type=float, default=0.4, help="palm = wrist + palm * (wrist - elbow)")
  ap.add_argument("--head-radius", type=float, default=0.11, help="G1 head radius for hand-on-head (m)")
  ap.add_argument("--out", required=True)
  a = ap.parse_args()

  _, _, out, _ = load_gvhmr_pred_file(a.gvhmr_pred, REPO / "third_party" / "GMR" / "assets" / "body_models")
  J = out.joints.detach().cpu().numpy()  # (T, J, 3), y-up
  c = np.loadtxt(a.csv, delimiter=",")
  T = min(len(J), len(c))
  J, c = J[:T], c[:T]
  stand = np.loadtxt(a.stand_csv, delimiter=",")[a.stand_frame]

  m = mujoco.MjModel.from_xml_path(str(ROBOT_XML_DICT["unitree_g1"]))
  d = mujoco.MjData(m)
  jadr = {m.joint(i).name: m.jnt_qposadr[i] for i in range(1, m.njnt)}
  body = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
  torso_id = body("torso_link")

  # G1 arm length (shoulder -> elbow -> hand) at the zero pose
  d.qpos[:] = 0
  d.qpos[3] = 1
  mujoco.mj_kinematics(m, d)
  g1_len = {s: np.linalg.norm(d.xpos[body(f"{s}_elbow_link")] - d.xpos[body(f"{s}_shoulder_pitch_link")])
            + np.linalg.norm(d.xpos[body(f"{s}_rubber_hand")] - d.xpos[body(f"{s}_elbow_link")]) for s in ("left", "right")}

  # robot sequence: stand legs/pelvis, fixed yaw, GMR upper body
  yaw0 = np.unwrap(R.from_quat(c[:, 3:7]).as_euler("ZYX")[:, 0]).mean()
  q = np.zeros((T, m.nq))
  for t in range(T):
    q[t, :3] = [c[0, 0], c[0, 1], stand[2]]
    q[t, 3:7] = R.from_euler("z", yaw0).as_quat()[[3, 0, 1, 2]]
    q[t, 7:] = c[t, 7:]
    q[t, 7:7 + 12] = stand[7:7 + 12]  # legs
  head_id = body("head_mocap")  # centre of the head mesh (which is attached to torso_link)
  # GVHMR under-reconstructs contacts too (closest palm-head 0.19 m, palm-palm 0.24 m for a hand
  # visibly on the head / a clap): contact weights are relative to each clip's closest approach
  palm_all = {s: J[:, WR[s]] + a.palm * (J[:, WR[s]] - J[:, EL[s]]) for s in ("left", "right")}
  dh_min = {s: np.linalg.norm(palm_all[s] - J[:, 15], axis=1).min() for s in ("left", "right")}
  dg_min = np.linalg.norm(palm_all["left"] - palm_all["right"], axis=1).min()

  def smooth01(x, a0, a1):  # 1 at x <= a1, 0 at x >= a0
    u = np.clip((a0 - x) / (a0 - a1), 0.0, 1.0)
    return u * u * (3 - 2 * u)

  prev = {}
  errs = {"left": [], "right": []}
  for t in range(T):
    Rh = torso_frame(J[t, 0], J[t, 12], J[t, 16], J[t, 17])
    d.qpos[:] = q[t]
    mujoco.mj_kinematics(m, d)
    Rg = d.xmat[torso_id].reshape(3, 3)
    head_g = d.xpos[head_id].copy()
    palms, targets = {}, {}
    for s in ("left", "right"):
      wr, el, sh = J[t, WR[s]], J[t, EL[s]], J[t, SH[s]]
      palm = wr + a.palm * (wr - el)
      palms[s] = palm
      h_len = np.linalg.norm(el - sh) + np.linalg.norm(wr - el) * (1 + a.palm)
      v = Rh.T @ (palm - sh) * (g1_len[s] / h_len)  # torso-frame vector, G1 scale
      targets[s] = d.xpos[body(f"{s}_shoulder_pitch_link")] + Rg @ v
      # contact: palm on the head -> same spot on the G1 head (head-relative, scaled to its size)
      rel = palm - J[t, 15]
      w = smooth01(np.linalg.norm(rel), dh_min[s] + 0.12, dh_min[s] + 0.02) if dh_min[s] < 0.3 else 0.0
      dirn = Rg @ (Rh.T @ rel)
      on_head = head_g + dirn / max(np.linalg.norm(dirn), 1e-6) * a.head_radius  # palm on the head surface
      targets[s] = (1 - w) * targets[s] + w * on_head
    # contact: clapping -> keep the human hand-to-hand gap around the mapped midpoint
    gap = palms["left"] - palms["right"]
    wc = smooth01(np.linalg.norm(gap), dg_min + 0.12, dg_min + 0.03) if dg_min < 0.3 else 0.0
    mid = 0.5 * (targets["left"] + targets["right"])
    g = Rg @ (Rh.T @ gap)
    g = (1 - wc) * g + wc * g / max(np.linalg.norm(g), 1e-6) * 0.07  # palms touching at the clap
    targets["left"] = (1 - wc) * targets["left"] + wc * (mid + 0.5 * g)
    targets["right"] = (1 - wc) * targets["right"] + wc * (mid - 0.5 * g)
    for s in ("left", "right"):
      target = targets[s]
      idx = [jadr[f"{s}_{n}_joint"] for n in ARM]
      jnt = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{s}_{n}_joint") for n in ARM]
      lo, hi = m.jnt_range[jnt, 0] + 1e-3, m.jnt_range[jnt, 1] - 1e-3
      q_gmr = np.clip(q[t, idx], lo, hi)
      x0 = np.clip(prev.get(s, q_gmr), lo, hi)
      hand = body(f"{s}_rubber_hand")

      def resid(x):
        d.qpos[idx] = x
        mujoco.mj_kinematics(m, d)
        return np.concatenate([5.0 * (d.xpos[hand] - target), 0.15 * (x - q_gmr), 0.4 * (x - x0)])

      sol = least_squares(resid, x0, bounds=(lo, hi), max_nfev=60)
      q[t, idx] = sol.x
      d.qpos[idx] = sol.x
      prev[s] = sol.x
      mujoco.mj_kinematics(m, d)
      errs[s].append(np.linalg.norm(d.xpos[hand] - target))

  # report the gesture: hand to top of head, hand to hand
  head_top = []
  hh = []
  for t in range(T):
    d.qpos[:] = q[t]
    mujoco.mj_kinematics(m, d)
    top = d.xpos[head_id]
    head_top.append([np.linalg.norm(d.xpos[body(f"{s}_rubber_hand")] - top) for s in ("left", "right")])
    hh.append(np.linalg.norm(d.xpos[body("left_rubber_hand")] - d.xpos[body("right_rubber_hand")]))
  head_top, hh = np.array(head_top), np.array(hh)
  print(f"[ik] {T} frames; IK error median L {np.median(errs['left'])*100:.1f} cm, R {np.median(errs['right'])*100:.1f} cm")
  print(f"[ik] closest hand to head centre: L {head_top[:, 0].min():.2f} m, R {head_top[:, 1].min():.2f} m; "
        f"closest hand-hand {hh.min():.2f} m")
  np.save(f"{a.out}.gesture.npy", np.concatenate([head_top, hh[:, None]], 1))
  csv = np.concatenate([q[:, :3], q[:, [4, 5, 6, 3]], q[:, 7:]], 1)
  np.savetxt(a.out, csv, delimiter=",", fmt="%.6f")
  print(f"[ik] wrote {a.out}")


if __name__ == "__main__":
  main()
