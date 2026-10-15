"""GVHMR result -> Unitree G1 motion with GMR, headless, at the clip's true frame rate.

GMR's scripts/gvhmr_to_robot.py assumes the GVHMR output is 30 fps and opens an
interactive viewer. Our broadcast clip is 25 fps (GVHMR's demo only *relabels* it as 30),
so here the source rate is set explicitly and frames are passed through 1:1.

Outputs (prefix = --out, e.g. data/retarget/kick_side):
  <prefix>.pkl  GMR format (root_pos, root_rot xyzw, dof_pos, fps)
  <prefix>.csv  Unitree/BeyondMimic convention: xyz, quat xyzw, 29 joint angles (mjlab input)
  <prefix>.mp4  offscreen render of the retargeted G1 (camera follows the pelvis)
  <prefix>_stats.json  heights, airtime, joint-limit hits

Run in the GMR env (OSMesa for rendering):
  MUJOCO_GL=osmesa OSMESA_LIB=... python tools/retarget_gvhmr.py \
      --gvhmr-pred outputs/gvhmr/<name>/hmr4d_results.pt --fps 25 --out data/retarget/<name>
"""

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch  # noqa: F401  (load torch before libOSMesa/LLVM, see tools/gl_run.py)

if os.environ.get("MUJOCO_GL", "").lower() == "osmesa":
  os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
  if os.environ.get("OSMESA_LIB"):
    import ctypes

    ctypes.CDLL(os.environ["OSMESA_LIB"], mode=ctypes.RTLD_GLOBAL)
  import OpenGL.GL  # noqa: F401

import mujoco

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "third_party" / "GMR"))
from general_motion_retargeting import GeneralMotionRetargeting as GMR  # noqa: E402
from general_motion_retargeting.params import ROBOT_XML_DICT  # noqa: E402
from general_motion_retargeting.utils.smpl import (  # noqa: E402
  get_gvhmr_data_offline_fast,
  load_gvhmr_pred_file,
)

FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")


def remove_yaw_trend(qpos, frames=None):
  """Remove a linear trend from the root heading (world yaw), e.g. drift caused by running
  GVHMR with a static-camera assumption on a turning camera. Root velocities are rotated by
  the same correction and re-integrated so the path bends back too. Joint angles unchanged.
  frames: optional (lo, hi) range used to fit the trend (default: whole clip)."""
  from scipy.spatial.transform import Rotation as Rot

  rot = Rot.from_quat(qpos[:, [4, 5, 6, 3]])  # wxyz -> xyzw
  yaw = np.unwrap(rot.as_euler("ZYX")[:, 0])
  t = np.arange(len(qpos))
  lo, hi = frames or (0, len(qpos) - 1)
  slope = np.polyfit(t[lo:hi + 1], yaw[lo:hi + 1], 1)[0]
  corr = -slope * (t - t[0])
  Rc = Rot.from_euler("z", corr)
  out = qpos.copy()
  out[:, [4, 5, 6, 3]] = (Rc * rot).as_quat()
  vel = np.diff(qpos[:, :3], axis=0)
  vel = Rc[:-1].apply(vel)
  out[1:, :3] = qpos[0, :3] + np.cumsum(vel, axis=0)
  return out, float(np.degrees(slope * (len(qpos) - 1)))


def render(model, qpos_seq, fps, path, width=640, height=480):
  import imageio

  data = mujoco.MjData(model)
  renderer = mujoco.Renderer(model, height, width)
  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_FREE
  cam.distance, cam.elevation, cam.azimuth = 3.2, -12.0, 90.0  # side view
  frames = []
  for q in qpos_seq:
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    cam.lookat[:] = [data.qpos[0], data.qpos[1], 0.6]
    renderer.update_scene(data, cam)
    frames.append(renderer.render())
  imageio.mimsave(path, frames, fps=fps, macro_block_size=1)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--gvhmr-pred", required=True)
  ap.add_argument("--fps", type=float, default=25.0, help="true frame rate of the source clip")
  ap.add_argument("--robot", default="unitree_g1")
  ap.add_argument("--out", required=True, help="output prefix")
  ap.add_argument("--ground-clearance", type=float, default=0.0,
                  help="lowest robot geom over the whole motion is placed at this height")
  ap.add_argument("--fix-heading", action="store_true", help="remove linear root-yaw drift")
  ap.add_argument("--heading-fit-frames", help="lo,hi frame range for the yaw trend fit")
  ap.add_argument("--no-render", action="store_true")
  a = ap.parse_args()

  out = Path(a.out)
  out.parent.mkdir(parents=True, exist_ok=True)
  body_models = REPO / "third_party" / "GMR" / "assets" / "body_models"
  smplx_data, body_model, smplx_output, height = load_gvhmr_pred_file(a.gvhmr_pred, body_models)
  smplx_data["mocap_frame_rate"] = torch.tensor(a.fps)
  frames, fps = get_gvhmr_data_offline_fast(smplx_data, body_model, smplx_output, tgt_fps=a.fps)
  print(f"[retarget] {len(frames)} frames @ {fps} fps, human height est {height:.2f} m")

  retarget = GMR(actual_human_height=height, src_human="smplx", tgt_robot=a.robot)
  qpos = np.stack([retarget.retarget(f).copy() for f in frames])  # (T, 7+29), quat wxyz
  yaw_removed = 0.0
  if a.fix_heading:
    rng = tuple(int(v) for v in a.heading_fit_frames.split(",")) if a.heading_fit_frames else None
    qpos, yaw_removed = remove_yaw_trend(qpos, rng)
    print(f"[retarget] removed {yaw_removed:.1f} deg of linear heading drift")

  # Ground: shift so the lowest geom point over the motion sits at the clearance height.
  model = mujoco.MjModel.from_xml_path(str(ROBOT_XML_DICT[a.robot]))
  data = mujoco.MjData(model)
  low, foot_z, pelvis_z = [], [], []
  foot_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in FOOT_BODIES]
  for q in qpos:
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    # lowest point of each geom's bounding sphere (conservative)
    low.append(np.min(data.geom_xpos[:, 2] - model.geom_rbound))
    foot_z.append(min(data.xpos[i, 2] for i in foot_ids))
    pelvis_z.append(data.qpos[2])
  shift = a.ground_clearance - float(np.min(low))
  qpos[:, 2] += shift
  foot_z = np.array(foot_z) + shift
  pelvis_z = np.array(pelvis_z) + shift

  jnt_rng = model.jnt_range[1:]  # skip the free joint
  at_limit = np.isclose(qpos[:, 7:], jnt_rng[:, 0], atol=1e-3) | np.isclose(qpos[:, 7:], jnt_rng[:, 1], atol=1e-3)
  names = [model.joint(i).name for i in range(1, model.njnt)]
  stats = {
    "frames": len(qpos), "fps": fps, "duration_s": len(qpos) / fps,
    "human_height_est_m": float(height), "ground_shift_m": shift, "yaw_drift_removed_deg": yaw_removed,
    "pelvis_z_min_max": [float(pelvis_z.min()), float(pelvis_z.max())],
    "lowest_foot_z_max": float(foot_z.max()),
    "frames_both_feet_above_10cm": int((foot_z > 0.10).sum()),
    "joint_limit_hits": {n: int(c) for n, c in zip(names, at_limit.sum(0)) if c},
  }
  (Path(f"{out}_stats.json")).write_text(json.dumps(stats, indent=1))
  print(json.dumps(stats, indent=1))

  root_xyzw = qpos[:, [4, 5, 6, 3]]
  with open(f"{out}.pkl", "wb") as f:
    pickle.dump({"fps": fps, "root_pos": qpos[:, :3], "root_rot": root_xyzw, "dof_pos": qpos[:, 7:],
                 "local_body_pos": None, "link_body_list": None}, f)
  csv = np.concatenate([qpos[:, :3], root_xyzw, qpos[:, 7:]], axis=1)
  np.savetxt(f"{out}.csv", csv, delimiter=",", fmt="%.6f")
  print(f"[retarget] wrote {out}.pkl/.csv")
  if not a.no_render:
    render(model, qpos, fps, f"{out}.mp4")
    print(f"[retarget] wrote {out}.mp4")


if __name__ == "__main__":
  main()
