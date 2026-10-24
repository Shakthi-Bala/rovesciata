"""Chain the celebration onto the kick: kick -> land -> get up -> (arms-wide jog) -> touchline run.

Each appended clip (retargeted CSV, footplant root) is
  1. cut to [start, end] (its own frame numbers) and resampled to the base rate (75 fps),
  2. time-warped at its start so playback speed ramps up from `--ease-in-speed` to 1 over
     `--ease-in-s`: a robot standing still can't be jogging in the next frame (the clips start
     mid-stride); likewise eased out at the very end, followed by a short settle,
  3. rigidly aligned (yaw by 2D Procrustes on the links, xy) so it starts where the previous
     part ended,
  4. joined with offset blending: the clip plays with its own velocities while the pose offset
     to the previous part's last frame decays to zero over `--blend-s`.

  python tools/stitch_celebration.py --base data/retarget/kick_with_landing_75fps.csv \
      --seg data/retarget/celeb_arms_..._25fps.csv:25:10:50 --seg data/retarget/celeb_run_..._25fps.csv:25:0:90 \
      --out data/retarget/kick_celebration_75fps
Run in the GMR env (MUJOCO_GL=osmesa OSMESA_LIB=... for the render). CSV: xyz, quat xyzw, 29 joints.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

import retarget_gvhmr as rg  # noqa: E402  (sets up GL + GMR paths)
from stitch_landing import load, procrustes_yaw

mujoco = rg.mujoco


def sample(q, t_in, t_out):
  """Linear joints/position, slerp root rotation; q is wxyz."""
  out = np.empty((len(t_out), q.shape[1]))
  for j in list(range(3)) + list(range(7, q.shape[1])):
    out[:, j] = np.interp(t_out, t_in, q[:, j])
  out[:, 3:7] = Slerp(t_in, R.from_quat(q[:, [4, 5, 6, 3]]))(np.clip(t_out, t_in[0], t_in[-1])).as_quat()[:, [3, 0, 1, 2]]
  return out


def warp_times(dur, fps, ease_in_s, v0, ease_out_s, v1):
  """Segment times played back at speed ramping v0 -> 1 (start) and 1 -> v1 (end)."""
  ts, s, dt = [0.0], 0.0, 1.0 / fps
  while s < dur:
    speed = 1.0
    if ease_in_s > 0:
      speed = min(speed, v0 + (1 - v0) * min(1.0, s / ease_in_s))
    if ease_out_s > 0 and s > dur - ease_out_s:
      speed = min(speed, v1 + (1 - v1) * (dur - s) / ease_out_s)
    s = min(dur, s + speed * dt)
    ts.append(s)
  ts = np.array(ts)
  return ts[np.concatenate([[True], np.diff(ts) > 1e-9])]  # no repeated final sample


def append(model, prev, seg, blend, by_velocity=False, by_root_yaw=False):
  dyaw = procrustes_yaw(model, prev[-1], seg[0])
  if by_root_yaw:  # standing gestures: keep the pelvis heading (whole-body Procrustes follows the arms)
    yaw_of = lambda qq: R.from_quat(qq[[4, 5, 6, 3]]).as_euler("ZYX")[0]
    dyaw = float(yaw_of(prev[-1]) - yaw_of(seg[0]))
  if by_velocity:  # running into a clip that travels sideways to its facing: match travel direction
    n = min(5, len(prev) - 1, len(seg) - 1)
    vp, vs = prev[-1, :2] - prev[-1 - n, :2], seg[n, :2] - seg[0, :2]
    dyaw = float(np.arctan2(vp[1], vp[0]) - np.arctan2(vs[1], vs[0]))
  rz = R.from_euler("z", dyaw)
  al = seg.copy()
  al[:, :2] = rz.apply(seg[:, :3] - seg[0, :3])[:, :2] + prev[-1, :2]
  al[:, 3:7] = (rz * R.from_quat(seg[:, [4, 5, 6, 3]])).as_quat()[:, [3, 0, 1, 2]]
  # offset blending: decaying offset (prev end - seg start) on z + joints, slerped on the root rotation
  off = prev[-1] - al[0]
  q_off = R.from_quat(prev[-1, [4, 5, 6, 3]]) * R.from_quat(al[0, [4, 5, 6, 3]]).inv()
  B = min(blend, len(al))
  for k in range(B):
    w = 1.0 - (k + 1) / (B + 1)
    w = w * w * (3 - 2 * w)
    al[k, 2] += w * off[2]
    al[k, 7:] += w * off[7:]
    r = R.from_rotvec(q_off.as_rotvec() * w) * R.from_quat(al[k, [4, 5, 6, 3]])
    al[k, 3:7] = r.as_quat()[[3, 0, 1, 2]]
  # ground velocity: carry the previous part's xy velocity into the clip and let the difference
  # decay over the blend (a runner can't stop - or start - in one frame)
  if len(prev) > 1 and len(al) > 1 and B > 0:
    n = min(3, len(prev) - 1, len(al) - 1)  # 3-frame velocities: robust to a spiky first frame
    dv = (prev[-1, :2] - prev[-1 - n, :2]) / n - (al[n, :2] - al[0, :2]) / n
    shift = np.zeros(2)
    for k in range(1, len(al)):
      w = 1.0 - min(k, B + 1) / (B + 1)
      shift += dv * w * w * (3 - 2 * w)
      al[k, :2] += shift
  return np.concatenate([prev, al[1:]]), float(np.degrees(dyaw))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--base", required=True)
  ap.add_argument("--base-fps", type=float, default=75.0)
  ap.add_argument("--seg", action="append", required=True,
                  help="csv:fps:start:end[:blend_s] (frames of that clip; optional per-segment blend)")
  ap.add_argument("--blend-s", type=float, default=0.4)
  ap.add_argument("--ease-in-s", type=float, default=0.8)
  ap.add_argument("--ease-in-seg", type=int, default=0, help="which --seg starts from standing still")
  ap.add_argument("--ease-in-speed", type=float, default=0.25)
  ap.add_argument("--ease-out-s", type=float, default=0.8)
  ap.add_argument("--ease-out-speed", type=float, default=0.3)
  ap.add_argument("--ease-out-seg", type=int, default=-1, help="which --seg slows to a stop (default: last)")
  ap.add_argument("--align-velocity-seg", type=int, action="append", default=[],
                  help="--seg index whose yaw is aligned by travel direction instead of body pose")
  ap.add_argument("--align-root-yaw", action="store_true", help="align every segment by pelvis heading")
  ap.add_argument("--settle-s", type=float, default=0.6, help="hold at the end (blended to the last pose)")
  ap.add_argument("--robot", default="unitree_g1")
  ap.add_argument("--out", required=True)
  ap.add_argument("--no-render", action="store_true")
  a = ap.parse_args()

  model = mujoco.MjModel.from_xml_path(str(rg.ROBOT_XML_DICT[a.robot]))
  fps = a.base_fps
  q = load(a.base)
  info = {"base_frames": len(q), "segments": []}
  for i, spec in enumerate(a.seg):
    parts = spec.split(":")
    path, sfps, s0, s1 = parts[:4]
    blend_s = float(parts[4]) if len(parts) > 4 else a.blend_s
    raw = load(path)[int(s0):int(s1) + 1]
    t_in = np.arange(len(raw)) / float(sfps)
    last = i == (a.ease_out_seg % len(a.seg))
    t_out = warp_times(t_in[-1], fps, a.ease_in_s if i == a.ease_in_seg else 0.0, a.ease_in_speed,
                       a.ease_out_s if last else 0.0, a.ease_out_speed)
    seg = sample(raw, t_in, t_out)
    n0 = len(q)
    q, dyaw = append(model, q, seg, int(round(blend_s * fps)), by_velocity=i in a.align_velocity_seg,
                     by_root_yaw=a.align_root_yaw)
    info["segments"].append({"csv": path, "frames": [int(s0), int(s1)], "start_frame": n0,
                             "added_frames": len(q) - n0, "yaw_deg": dyaw})
  if a.settle_s > 0:
    q = np.concatenate([q, np.repeat(q[-1:], int(round(a.settle_s * fps)), axis=0)])

  # ground check (GMR model; reground_mjlab.py fixes the mjlab model afterwards)
  data = mujoco.MjData(model)
  low = []
  for qq in q:
    data.qpos[:] = qq
    mujoco.mj_forward(model, data)
    low.append(rg.lowest_collision_point(model, data))
  low = np.array(low)
  sp = np.linalg.norm(np.diff(q[:, :2], axis=0), axis=1) * fps
  info.update({"frames": len(q), "fps": fps, "duration_s": len(q) / fps,
               "lowest_point_min_max_after_base": [float(low[info["base_frames"]:].min()),
                                                   float(low[info["base_frames"]:].max())],
               "root_speed_max_mps": float(sp.max()), "root_speed_mean_celebration_mps":
               float(sp[info["base_frames"]:].mean())})
  out = Path(a.out)
  Path(f"{out}_stats.json").write_text(json.dumps(info, indent=1))
  csv = np.concatenate([q[:, :3], q[:, [4, 5, 6, 3]], q[:, 7:]], axis=1)
  np.savetxt(f"{out}.csv", csv, delimiter=",", fmt="%.6f")
  print(json.dumps(info, indent=1))
  if not a.no_render:
    rg.render(model, q, fps, f"{out}.mp4")
    print(f"[stitch] wrote {out}.mp4")


if __name__ == "__main__":
  main()
