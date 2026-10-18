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


def lowest_collision_point(model, data):
  """Lowest z over collision geoms (contype/conaffinity != 0). Visual meshes are skipped:
  their bounding spheres are far larger than the parts and made the robot float."""
  low = np.inf
  for g in range(model.ngeom):
    if model.geom_bodyid[g] == 0:  # floor / world geoms
      continue
    if model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0:
      continue
    t, r, z = model.geom_type[g], model.geom_size[g, 0], data.geom_xpos[g, 2]
    if t == mujoco.mjtGeom.mjGEOM_SPHERE:
      low = min(low, z - r)
    elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
      axis_z = data.geom_xmat[g].reshape(3, 3)[2, 2]
      low = min(low, z - abs(axis_z) * model.geom_size[g, 1] - r)
    else:
      low = min(low, z - model.geom_rbound[g])
  return low


def physics_root(model, qpos, fps, takeoff=None, airtime=0.8, land_com_z=0.2,
                 takeoff_to_contact=0.32, g=9.81, pin_after_landing=False, flight_vel="fit"):
  """Rebuild the root trajectory (joint angles untouched) for a run-up + jump motion:
    run-up [0, takeoff]: shift each frame vertically so the lowest collision point is on the
      ground (smoothed);
    flight (takeoff, end]: centre of mass follows a ballistic arc that leaves the ground at
      takeoff and comes down to land_com_z after `airtime` seconds; horizontal COM velocity is
      constant (least-squares line through the reconstructed COM); frames whose lowest point
      would go below the floor are lifted onto it (landing contact).
  Monocular reconstruction (esp. GVHMR in static-camera mode on a moving camera) drifts in
  height; a free-flying body has no such freedom, so this removes the drift where physics
  pins it down. airtime / takeoff_to_contact come from timing the live broadcast.
  takeoff=None: kick frame (highest foot) minus takeoff_to_contact."""
  data = mujoco.MjData(model)
  foot_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in FOOT_BODIES]
  T = len(qpos)
  low, com, foot_max = np.zeros(T), np.zeros((T, 3)), np.zeros(T)
  for t, q in enumerate(qpos):
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    low[t] = lowest_collision_point(model, data)
    com[t] = data.subtree_com[1]
    foot_max[t] = max(data.xpos[i, 2] for i in foot_ids)
  kick = int(np.argmax(foot_max))
  if takeoff is None:
    takeoff = max(1, kick - int(round(takeoff_to_contact * fps)))
  out = qpos.copy()
  # run-up: ground contact every frame (moving-average smoothed offset)
  dz = -low[: takeoff + 1]
  k = min(5, len(dz))
  dz = np.convolve(np.pad(dz, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")
  out[: takeoff + 1, 2] += dz
  # flight: ballistic COM
  z0 = com[takeoff, 2] + dz[-1]
  v0 = (land_com_z - z0 + 0.5 * g * airtime**2) / airtime
  t = (np.arange(takeoff + 1, T) - takeoff) / fps
  out[takeoff + 1:, 2] += (z0 + v0 * t - 0.5 * g * t**2) - com[takeoff + 1:, 2]
  if T - takeoff > 3:  # constant horizontal COM velocity, anchored at takeoff
    ts = np.arange(takeoff, T) - takeoff
    if isinstance(flight_vel, np.ndarray):  # explicit (e.g. from the un-stitched clip)
      vel = flight_vel
    elif flight_vel == "takeoff":
      # Momentum is conserved in flight: carry the run-up's COM velocity at takeoff. (A fit over
      # all later frames breaks once landing/get-up frames follow: 1.85 -> 0.43 m/s at takeoff.)
      k = max(2, int(round(0.06 * fps)))
      vel = (com[takeoff, :2] - com[takeoff - k, :2]) / k
    else:  # least-squares fit over the remaining frames (all flight when the clip ends mid-air)
      xy = com[takeoff:, :2] - com[takeoff, :2]
      vel = (ts[:, None] * xy).sum(0) / (ts**2).sum()
    out[takeoff + 1:, :2] += (com[takeoff, :2] + vel * ts[1:, None]) - com[takeoff + 1:, :2]
  # landing: once the arc brings the body down, the floor holds it (no penetration)
  landed = []
  for t_ in range(takeoff + 1, T):
    data.qpos[:] = out[t_]
    mujoco.mj_forward(model, data)
    lo = lowest_collision_point(model, data)
    if lo < 0:
      out[t_, 2] -= lo
      landed.append(t_)
  if pin_after_landing and landed:
    # After touchdown (lying, rolling, getting up) the body stays on the floor: lowest point
    # pinned to the ground every frame (smoothed), and horizontal motion = the motion's own
    # displacement from the touchdown frame (no more ballistic drift).
    t_land = landed[0]
    lows = np.zeros(T - t_land)
    for i, t_ in enumerate(range(t_land, T)):
      data.qpos[:] = out[t_]
      mujoco.mj_forward(model, data)
      lows[i] = lowest_collision_point(model, data)
    k = min(5, len(lows))
    lows = np.convolve(np.pad(lows, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    out[t_land:, 2] -= lows
    # horizontal: decelerate smoothly from the flight velocity into the motion's own velocity
    # (sliding to a stop over ~tau) instead of stopping dead in one frame
    v_flight = (out[t_land, :2] - out[t_land - 1, :2])
    v_motion = np.diff(qpos[t_land - 1:, :2], axis=0)
    w = np.exp(-np.arange(len(v_motion)) / (0.15 * fps))[:, None]
    v = w * v_flight + (1 - w) * v_motion
    out[t_land:, :2] = out[t_land - 1, :2] + np.cumsum(v, axis=0)
  info = {"takeoff_frame": int(takeoff), "kick_frame": int(kick), "takeoff_com_vz": float(v0),
          "first_ground_contact_after_takeoff": landed[0] if landed else None,
          "pinned_after_landing": bool(pin_after_landing and landed),
          "com_apex_gain_m": float(max(v0, 0) ** 2 / (2 * g)),
          "com_horizontal_speed": float(np.linalg.norm(vel) * fps) if T - takeoff > 3 else None,
          "flight_vel_per_frame": vel.tolist() if T - takeoff > 3 else None}
  return out, info


def footplant_root(model, qpos, contact_z=0.06, smooth=5):
  """Rebuild the horizontal root path of a run filmed by a panning camera (GVHMR static-camera
  mode then shows the runner nearly on the spot). A planted foot doesn't slide: whenever the
  lower foot is near the ground, the root moves so that foot keeps its world xy; with both feet
  up (flight phase of a run) the root keeps its last velocity. Vertically, the lowest collision
  point is put on the ground every frame (smoothed). Joint angles are untouched."""
  data = mujoco.MjData(model)
  foot_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in FOOT_BODIES]
  T = len(qpos)
  low = np.zeros(T)
  feet = np.zeros((T, 2, 3))
  for t, q in enumerate(qpos):
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    low[t] = lowest_collision_point(model, data)
    feet[t] = [data.xpos[i] for i in foot_ids]
  k = min(smooth, T)
  lz = np.convolve(np.pad(low, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")
  out = qpos.copy()
  out[:, 2] -= lz
  feet[:, :, 2] -= lz[:, None]
  rel = feet[:, :, :2] - qpos[:, None, :2]  # foot xy relative to the root (pose only)
  vel = np.zeros(2)
  stance_frames = 0
  for t in range(1, T):
    st = int(np.argmin(feet[t, :, 2]))
    if feet[t, st, 2] < contact_z and feet[t - 1, st, 2] < contact_z:
      vel = -(rel[t, st] - rel[t - 1, st])  # foot fixed in the world
      stance_frames += 1
    out[t, :2] = out[t - 1, :2] + vel
  info = {"stance_frames": stance_frames, "mean_speed_mps": None}
  return out, info


def apply_spine_bend(smplx_data, body_model, profile: str):
  """Add forward trunk flexion (deg, piecewise-linear "frame:deg,frame:deg,...") split evenly over
  the SMPL-X spine1/2/3 joints, then re-run the body model. Monocular reconstruction loses lean
  toward/away from the camera (depth ambiguity): Carvajal crouched over the ball came out ~10 deg
  from vertical. Legs and the root are untouched, so foot placement does not change."""
  from scipy.spatial.transform import Rotation as Rot

  keys = sorted((int(f), float(v)) for f, v in (kv.split(":") for kv in profile.split(",")))
  pose = np.asarray(smplx_data["pose_body"], dtype=np.float64).copy()
  T = len(pose)
  deg = np.interp(np.arange(T), [k for k, _ in keys], [v for _, v in keys])
  for j in (3, 6, 9):  # spine1, spine2, spine3 (SMPL-X body joint index; pose_body is joints 1..21)
    sl = slice((j - 1) * 3, j * 3)
    add = Rot.from_rotvec(np.stack([np.radians(deg / 3), np.zeros(T), np.zeros(T)], 1))  # about local x
    pose[:, sl] = (Rot.from_rotvec(pose[:, sl]) * add).as_rotvec()
  smplx_data["pose_body"] = pose.astype(np.float32)
  out = body_model(
    betas=torch.tensor(smplx_data["betas"]).float().view(1, -1),
    global_orient=torch.tensor(smplx_data["root_orient"]).float(),
    body_pose=torch.tensor(smplx_data["pose_body"]).float(),
    transl=torch.tensor(smplx_data["trans"]).float(),
    left_hand_pose=torch.zeros(T, 45).float(), right_hand_pose=torch.zeros(T, 45).float(),
    jaw_pose=torch.zeros(T, 3).float(), leye_pose=torch.zeros(T, 3).float(), reye_pose=torch.zeros(T, 3).float(),
    return_full_pose=True)
  return smplx_data, out


def trunk_lean_deg(smplx_output):
  J = smplx_output.joints.detach().cpu().numpy()
  v = J[:, 12] - J[:, 0]
  v /= np.linalg.norm(v, axis=1, keepdims=True)
  return np.degrees(np.arccos(np.clip(v[:, 1], -1, 1)))  # GVHMR global frame is y-up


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
                  help="lowest collision geom over the whole motion is placed at this height")
  ap.add_argument("--fix-heading", action="store_true", help="remove linear root-yaw drift")
  ap.add_argument("--heading-fit-frames", help="lo,hi frame range for the yaw trend fit")
  ap.add_argument("--physics-root", action="store_true",
                  help="ground contact during run-up + ballistic COM in flight (see physics_root)")
  ap.add_argument("--takeoff-frame", type=int)
  ap.add_argument("--airtime", type=float, default=0.8, help="takeoff -> landing (s), real time")
  ap.add_argument("--land-com-z", type=float, default=0.2, help="COM height when landing on the back")
  ap.add_argument("--footplant-root", action="store_true",
                  help="horizontal root from planted feet (runs filmed by a panning camera)")
  ap.add_argument("--spine-bend", default=None,
                  help='extra forward trunk flexion, "frame:deg,..." (fixes monocular lean loss)')
  ap.add_argument("--no-render", action="store_true")
  a = ap.parse_args()

  out = Path(a.out)
  out.parent.mkdir(parents=True, exist_ok=True)
  body_models = REPO / "third_party" / "GMR" / "assets" / "body_models"
  smplx_data, body_model, smplx_output, height = load_gvhmr_pred_file(a.gvhmr_pred, body_models)
  smplx_data["mocap_frame_rate"] = torch.tensor(a.fps)
  if a.spine_bend:
    before = trunk_lean_deg(smplx_output)
    smplx_data, smplx_output = apply_spine_bend(smplx_data, body_model, a.spine_bend)
    after = trunk_lean_deg(smplx_output)
    print(f"[retarget] spine bend {a.spine_bend}: trunk lean {np.round(before[::3]).astype(int).tolist()} -> "
          f"{np.round(after[::3]).astype(int).tolist()} deg")
  frames, fps = get_gvhmr_data_offline_fast(smplx_data, body_model, smplx_output, tgt_fps=a.fps)
  print(f"[retarget] {len(frames)} frames @ {fps} fps, human height est {height:.2f} m")

  retarget = GMR(actual_human_height=height, src_human="smplx", tgt_robot=a.robot)
  qpos = np.stack([retarget.retarget(f).copy() for f in frames])  # (T, 7+29), quat wxyz
  yaw_removed = 0.0
  if a.fix_heading:
    rng = tuple(int(v) for v in a.heading_fit_frames.split(",")) if a.heading_fit_frames else None
    qpos, yaw_removed = remove_yaw_trend(qpos, rng)
    print(f"[retarget] removed {yaw_removed:.1f} deg of linear heading drift")

  model = mujoco.MjModel.from_xml_path(str(ROBOT_XML_DICT[a.robot]))
  data = mujoco.MjData(model)
  phys = None
  if a.physics_root:
    qpos, phys = physics_root(model, qpos, fps, a.takeoff_frame, a.airtime, a.land_com_z)
    print(f"[retarget] physics root: {phys}")
  if a.footplant_root:
    qpos, phys = footplant_root(model, qpos)
    phys["mean_speed_mps"] = float(np.linalg.norm(qpos[-1, :2] - qpos[0, :2]) / (len(qpos) / fps))
    print(f"[retarget] footplant root: {phys}")

  # Ground: shift so the lowest geom point over the motion sits at the clearance height.
  low, foot_z, pelvis_z = [], [], []
  foot_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in FOOT_BODIES]
  for q in qpos:
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    low.append(lowest_collision_point(model, data))
    foot_z.append(min(data.xpos[i, 2] for i in foot_ids))
    pelvis_z.append(data.qpos[2])
  shift = 0.0 if (a.physics_root or a.footplant_root) else a.ground_clearance - float(np.min(low))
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
    "lowest_point_min_m": float(np.min(low) + shift),
    "joint_limit_hits": {n: int(c) for n, c in zip(names, at_limit.sum(0)) if c},
  }
  if phys:
    stats["physics_root"] = phys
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
