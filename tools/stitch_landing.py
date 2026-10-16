"""Stitch the landing + get-up (close-up camera) onto the bicycle kick (side camera).

The side replay ends mid-fall, so the policy had no reference for landing. The close-up shot
(real-time) shows strike -> landing -> lying -> getting up. Both clips contain the strike, so:
  1. resample the close-up motion to the kick's rate (75 fps),
  2. find the strike in each (kicking foot highest) and rigidly align the close-up to the kick at
     that instant (heading yaw + horizontal position),
  3. kick up to the strike, a short crossfade, then the close-up from its strike onward,
  4. rebuild the root with physics: ground contact in the run-up, ballistic centre of mass from
     takeoff until touchdown, then the lowest point pinned to the floor (lying / getting up).

Run in the GMR env (MUJOCO_GL=osmesa OSMESA_LIB=... for the render):
  python tools/stitch_landing.py --kick-csv <raw side, 75 fps> --land-csv <raw close-up, 25 fps> \
      --out data/retarget/kick_with_landing --airtime 0.8
CSV convention in and out: xyz, quat xyzw, 29 joints (Unitree/mjlab).
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

import retarget_gvhmr as rg  # noqa: E402  (sets up GL + GMR paths)

mujoco = rg.mujoco


def load(csv):
  c = np.loadtxt(csv, delimiter=",")
  q = np.concatenate([c[:, :3], c[:, [6, 3, 4, 5]], c[:, 7:]], axis=1)  # -> wxyz
  return q


def resample(q, fps_in, fps_out):
  t_in = np.arange(len(q)) / fps_in
  t_out = np.arange(0, t_in[-1] + 1e-9, 1 / fps_out)
  out = np.empty((len(t_out), q.shape[1]))
  for j in list(range(3)) + list(range(7, q.shape[1])):
    out[:, j] = np.interp(t_out, t_in, q[:, j])
  rot = Slerp(t_in, R.from_quat(q[:, [4, 5, 6, 3]]))(t_out)
  out[:, 3:7] = rot.as_quat()[:, [3, 0, 1, 2]]
  return out


def foot_heights(model, q):
  data = mujoco.MjData(model)
  ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in rg.FOOT_BODIES]
  h = np.zeros((len(q), 2))
  for t, qq in enumerate(q):
    data.qpos[:] = qq
    mujoco.mj_forward(model, data)
    h[t] = [data.xpos[i, 2] for i in ids]
  return h


def yaw(qwxyz):
  return R.from_quat(qwxyz[[1, 2, 3, 0]]).as_euler("ZYX")[0]


def body_points(model, q):
  """World positions of all bodies (excluding world) for one configuration."""
  data = mujoco.MjData(model)
  data.qpos[:] = q
  mujoco.mj_forward(model, data)
  return data.xpos[1:].copy()


def procrustes_yaw(model, qa, qb):
  """Yaw (about z) that best maps body b's pelvis-relative link positions onto body a's
  (2D Procrustes). Well defined even when the pelvis is horizontal or upside down, unlike the
  heading angle of the root quaternion."""
  pa, pb = body_points(model, qa), body_points(model, qb)
  pa, pb = (pa - pa[0])[:, :2], (pb - pb[0])[:, :2]
  h = (pb[:, 0] * pa[:, 0] + pb[:, 1] * pa[:, 1]).sum(), (pb[:, 0] * pa[:, 1] - pb[:, 1] * pa[:, 0]).sum()
  return float(np.arctan2(h[1], h[0]))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--kick-csv", required=True)
  ap.add_argument("--kick-fps", type=float, default=75.0)
  ap.add_argument("--land-csv", required=True)
  ap.add_argument("--land-fps", type=float, default=25.0)
  ap.add_argument("--blend-s", type=float, default=0.2)
  ap.add_argument("--airtime", type=float, default=0.8)
  ap.add_argument("--robot", default="unitree_g1")
  ap.add_argument("--out", required=True)
  ap.add_argument("--no-render", action="store_true")
  a = ap.parse_args()

  model = mujoco.MjModel.from_xml_path(str(rg.ROBOT_XML_DICT[a.robot]))
  fps = a.kick_fps
  kick = load(a.kick_csv)
  land = resample(load(a.land_csv), a.land_fps, fps)

  hk, hl = foot_heights(model, kick), foot_heights(model, land)
  foot = int(np.argmax(hk.max(0)))  # kicking foot (same leg in both clips)
  ks, kc = int(np.argmax(hk[:, foot])), int(np.argmax(hl[:, foot]))
  print(f"[stitch] kicking foot {rg.FOOT_BODIES[foot]}: strike at kick frame {ks}, close-up frame {kc} "
        f"(foot height {hk[ks, foot]:.2f} vs {hl[kc, foot]:.2f} m)")

  # Join point: after the strike, the pair (side frame i, close-up frame j) whose poses match best
  # (joint-space distance) with consistent timing (i - ks ~ j - kc). Joining right at the strike
  # meant up to 1.3 rad joint jumps inside a 0.08 s blend -> the policy failed just after the strike.
  half = max(1, int(round(a.blend_s * fps)) // 2)
  side_after = range(ks, len(kick) - 1 - half)  # leave room for the full blend
  best = None
  for i in side_after:
    for j in range(kc, min(len(land), kc + int(0.6 * fps))):
      cost = np.linalg.norm(kick[i, 7:] - land[j, 7:]) + 2.0 * abs((i - ks) - (j - kc)) / fps
      if best is None or cost < best[0]:
        best = (cost, i, j)
  _, i0, j0 = best
  print(f"[stitch] pose-matched join: side frame {i0} (+{(i0 - ks) / fps:.3f} s after strike) <-> close-up "
        f"frame {j0} (+{(j0 - kc) / fps:.3f} s), joint distance {np.linalg.norm(kick[i0, 7:] - land[j0, 7:]):.2f} rad")

  # rigid alignment of the close-up to the kick at the join (yaw + xy)
  # the root-quaternion yaw is ill-defined near-inverted (it flipped -55 -> +89 deg between join
  # choices); for the yaw candidate, fix the close-up's root yaw first, then Procrustes on the links
  dyaw = procrustes_yaw(model, kick[i0], land[j0])
  rz = R.from_euler("z", dyaw)
  al = land.copy()
  al[:, :2] = rz.apply(land[:, :3] - land[j0, :3])[:, :2] + kick[i0, :2]
  al[:, 3:7] = (rz * R.from_quat(land[:, [4, 5, 6, 3]])).as_quat()[:, [3, 0, 1, 2]]

  # kick until the join, crossfade (half before / half after the join on both clips), then close-up
  B = max(2, int(round(a.blend_s * fps)))
  h = B // 2
  h = min(h, i0 - ks, j0, len(kick) - 1 - i0 - 1, len(al) - 1 - j0 - 1)
  blend = []
  for k in range(-h, h + 1):
    w = (k + h + 1) / (2 * h + 2)
    qa, qb = kick[i0 + k], al[j0 + k]
    q = (1 - w) * qa + w * qb
    q[3:7] = Slerp([0, 1], R.from_quat([qa[[4, 5, 6, 3]], qb[[4, 5, 6, 3]]]))(w).as_quat()[[3, 0, 1, 2]]
    blend.append(q)
  qpos = np.concatenate([kick[:i0 - h], np.array(blend), al[j0 + h + 1:]])
  B = len(blend)
  print(f"[stitch] {i0 - h} kick + {B} blend + {len(al) - j0 - h - 1} close-up frames = {len(qpos)} "
        f"({len(qpos) / fps:.2f} s); yaw offset {np.degrees(dyaw):.1f} deg")

  # Flight velocity exactly as in the kick-only motion the policy already tracks (fit over the
  # side clip's own flight frames); estimating it from the run-up's last frames tilted the flight
  # path by up to 0.26 m at the strike, and the warm-started policy failed right after takeoff.
  _, kick_phys = rg.physics_root(model, kick.copy(), fps, airtime=a.airtime)
  v_fl = np.array(kick_phys["flight_vel_per_frame"])
  qpos, phys = rg.physics_root(model, qpos, fps, airtime=a.airtime, pin_after_landing=True, flight_vel=v_fl)
  print(f"[stitch] physics root: {phys}")

  out = Path(a.out)
  out.parent.mkdir(parents=True, exist_ok=True)
  data = mujoco.MjData(model)
  low = []
  for q in qpos:
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    low.append(rg.lowest_collision_point(model, data))
  stats = {"frames": len(qpos), "fps": fps, "duration_s": len(qpos) / fps, "strike_kick_frame": ks,
           "strike_closeup_frame": kc, "join_kick_frame": i0, "join_closeup_frame": j0, "blend_frames": B, "yaw_offset_deg": float(np.degrees(dyaw)),
           "lowest_point_min_m": float(np.min(low)), "final_pelvis_z": float(qpos[-1, 2]),
           "physics_root": phys}
  Path(f"{out}_stats.json").write_text(json.dumps(stats, indent=1))
  csv = np.concatenate([qpos[:, :3], qpos[:, [4, 5, 6, 3]], qpos[:, 7:]], axis=1)
  np.savetxt(f"{out}.csv", csv, delimiter=",", fmt="%.6f")
  print(f"[stitch] wrote {out}.csv  ({json.dumps({k: stats[k] for k in ('duration_s', 'lowest_point_min_m', 'final_pelvis_z')})})")
  if not a.no_render:
    rg.render(model, qpos, fps, f"{out}.mp4")
    print(f"[stitch] wrote {out}.mp4")


if __name__ == "__main__":
  main()
