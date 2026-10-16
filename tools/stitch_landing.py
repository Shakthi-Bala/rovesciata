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


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--kick-csv", required=True)
  ap.add_argument("--kick-fps", type=float, default=75.0)
  ap.add_argument("--land-csv", required=True)
  ap.add_argument("--land-fps", type=float, default=25.0)
  ap.add_argument("--blend-s", type=float, default=0.08)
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

  # rigid alignment of the close-up to the kick at the strike (yaw + xy)
  dyaw = yaw(kick[ks, 3:7]) - yaw(land[kc, 3:7])
  rz = R.from_euler("z", dyaw)
  al = land.copy()
  al[:, :2] = rz.apply(land[:, :3] - land[kc, :3])[:, :2] + kick[ks, :2]
  al[:, 3:7] = (rz * R.from_quat(land[:, [4, 5, 6, 3]])).as_quat()[:, [3, 0, 1, 2]]

  # kick until the strike, crossfade, then the close-up
  B = max(1, int(round(a.blend_s * fps)))
  B = min(B, len(kick) - ks - 1, len(al) - kc - 1)
  blend = []
  for j in range(B):
    w = (j + 1) / (B + 1)
    q = (1 - w) * kick[ks + j] + w * al[kc + j]
    q[3:7] = Slerp([0, 1], R.from_quat([kick[ks + j, [4, 5, 6, 3]], al[kc + j, [4, 5, 6, 3]]]))(w).as_quat()[[3, 0, 1, 2]]
    blend.append(q)
  qpos = np.concatenate([kick[:ks], np.array(blend), al[kc + B:]])
  print(f"[stitch] {ks} kick + {B} blend + {len(al) - kc - B} close-up frames = {len(qpos)} "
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
           "strike_closeup_frame": kc, "blend_frames": B, "yaw_offset_deg": float(np.degrees(dyaw)),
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
