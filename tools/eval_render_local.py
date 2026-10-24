"""Headless evaluation + video for an mjlab tracking policy, using local files only.

mjlab's play.py always opens a viewer and its tracking evaluate.py pulls the motion and
checkpoint from WandB. This script takes a local checkpoint + motion NPZ, runs every env
from the start of the motion, reports the same metrics as mjlab's evaluate.py, and renders
env 0 to an mp4.

  third_party/mjlab/.venv/bin/python tools/eval_render_local.py \
      --checkpoint-file logs/rsl_rl/g1_tracking/<run>/model_<N>.pt \
      --motion-file data/motions/dance1_subject2.npz --output-dir outputs/eval/<name>
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import cast

os.environ.setdefault("MUJOCO_GL", "egl")

import mediapy
import torch
import tyro

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.mdp.commands import MotionCommand
from mjlab.tasks.tracking.mdp.metrics import (
  compute_ee_orientation_error,
  compute_ee_position_error,
  compute_joint_velocity_error,
  compute_mpkpe,
  compute_root_relative_mpkpe,
)
from mjlab.utils.torch import configure_torch_backends


def _use_recorded_crosses(command, env, path: str, position: bool = True) -> None:
  import math

  import numpy as np

  d = np.load(path)
  dev = command.device
  pos, vel = torch.tensor(d["pos_rel"], device=dev), torch.tensor(d["vel"], device=dev)
  remaining = torch.tensor(d["arrive"] - float(d["t_after"]), device=dev, dtype=torch.float32)
  dc = torch.tensor(d["target_dir"], device=dev, dtype=torch.float32)  # crosser: ball -> target
  f = command.fwd
  r = torch.stack([f[1], -f[0], torch.zeros_like(f[0])])
  az = math.radians(command.cfg.cross_from_deg)
  uk = -(math.cos(az) * f + math.sin(az) * r)  # kicker: direction the training crosses travel
  yaw = math.atan2(float(uk[1]), float(uk[0])) - math.atan2(float(dc[1]), float(dc[0]))
  c, s = math.cos(yaw), math.sin(yaw)
  R = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=dev)
  pos, vel = pos.float() @ R.T, vel.float() @ R.T
  N = len(pos)
  if position:
    # The kicker reads the cross: shift its run-up so its strike point sits where the ball comes
    # down through strike height (pos_rel is relative to that point, z = 0 at strike height).
    a_ = 0.5 * 9.81
    disc = vel[:, 2] ** 2 + 4 * a_ * pos[:, 2]
    t_h = (vel[:, 2] + disc.clamp(min=0.0).sqrt()) / (2 * a_)  # descending crossing
    ok = disc >= 0
    t_h = torch.where(ok, t_h, remaining.float())
    p_h = pos + vel * t_h[:, None] + 0.5 * torch.tensor([0.0, 0.0, -9.81], device=dev) * t_h[:, None] ** 2
    shift = torch.where(ok[:, None], p_h, torch.zeros_like(p_h))
    pos = pos - shift
    remaining = torch.where(ok, t_h, remaining.float())
    hs = shift[:, :2].norm(dim=-1)
    print(f"[eval_render_local] kicker repositioned for {int(ok.sum())}/{N} crosses: shift median "
          f"{float(hs.median()):.2f} m, 90th pct {float(hs.quantile(0.9)):.2f} m")
  print(f"[eval_render_local] replaying {N} recorded crosses (yaw {math.degrees(yaw):.1f} deg, "
        f"median remaining flight {float(remaining.median()):.2f} s)")

  def sample(env_ids):
    j = env_ids % N
    origin = env.scene.env_origins[env_ids]
    command.launch_pos[env_ids] = pos[j] + command.contact_point_m[None] + origin
    command.launch_vel[env_ids] = vel[j]
    command.launch_time[env_ids] = command.t_contact - remaining[j]

  command._sample_cross = sample
  # Re-run the full reset with the recorded crosses in place: patching only the ball after the
  # initial reset scored 40 % vs 79 % for the same crosses sampled inside the reset.
  env.reset()


def main(
  checkpoint_file: str,
  motion_file: str,
  output_dir: str,
  task: str = "Mjlab-Tracking-Flat-Unitree-G1",
  num_envs: int = 256,
  device: str = "cuda:0",
  video_width: int = 960,
  video_height: int = 540,
  no_terminations: bool = False,
  single_kick: bool = False,
  flight_time_s: float = 1.5,
  cam_distance: float | None = None,
  cam_azimuth: float | None = None,
  cam_elevation: float | None = None,
  seed: int | None = None,
  render_env: int = 0,
  extra_envs: int | None = None,
  goal_cam: bool = False,
  no_ghost: bool = False,
  dump_states: bool = False,
  no_video: bool = False,
  cross_file: str | None = None,
  cross_no_position: bool = False,
):
  """Evaluate a tracking checkpoint from the motion start and render env 0.

  Args:
    checkpoint_file: rsl_rl checkpoint (model_<iter>.pt).
    motion_file: mjlab motion NPZ the policy was trained on.
    output_dir: Where metrics.json and rollout.mp4 are written.
    task: mjlab task id.
    num_envs: Parallel episodes for the metrics.
    device: Torch/Warp device.
    video_width: Render width.
    video_height: Render height.
    no_terminations: Disable early termination (to watch a policy that falls).
    single_kick: Ball task: one kick per episode, reference frozen at its last frame, no
      early termination, episode extended by flight_time_s so the ball can reach the goal;
      goals are counted from the simulated ball crossing the goal line.
    flight_time_s: Extra episode time after the motion ends (single_kick).
    cam_distance / cam_azimuth / cam_elevation: Override the render camera.
    seed: Env seed (same seed -> same rollouts, so a scoring env can be re-rendered).
    dump_states: Save render_env's qpos per step + the compiled model (states.npz, model.mjb)
      for offline rendering (tools/blender_render.py).
    no_video: Skip the OSMesa video (with dump_states: fast state export only).
    cross_file: Ball task: replay crosses delivered by the crosser policy (tools/eval_cross.py
      crosses.npz) instead of scripted ones; env i gets cross i mod N, rotated so the crosser's
      delivery direction matches the kicker's training crosses (from its front-right) and
      timed so the predicted arrival coincides with the strike.
    render_env: Env index that is rendered (and whose episode defines the video length).
    extra_envs: Neighbouring envs drawn around render_env (0 = clean single robot).
    goal_cam: Ball task: fixed side-on camera centred between the strike point and the goal.
    no_ghost: Hide the translucent reference robot.
  """
  configure_torch_backends()
  out = Path(output_dir)
  out.mkdir(parents=True, exist_ok=True)

  env_cfg = load_env_cfg(task, play=False)
  agent_cfg = load_rl_cfg(task)
  motion_cmd = env_cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  motion_cmd.motion_file = str(Path(motion_file).resolve())
  # Same evaluation protocol as mjlab's evaluate.py.
  motion_cmd.sampling_mode = "start"
  env_cfg.observations["actor"].enable_corruption = True
  env_cfg.events.pop("push_robot", None)
  env_cfg.scene.num_envs = num_envs
  env_cfg.viewer.width = video_width
  env_cfg.viewer.height = video_height
  ee_body_names = env_cfg.terminations["ee_body_pos"].params["body_names"]
  if no_terminations or single_kick:
    env_cfg.terminations = {k: v for k, v in env_cfg.terminations.items() if k == "time_out"}
  if single_kick:
    import numpy as np

    n_frames = np.load(motion_cmd.motion_file)["joint_pos"].shape[0]
    motion_cmd.hold_at_end = True
    env_cfg.episode_length_s = n_frames * env_cfg.decimation * env_cfg.sim.mujoco.timestep + flight_time_s
  if goal_cam or no_ghost:  # (goal_cam: the ghost would also draw a translucent copy of the goal entity)
    motion_cmd.debug_vis = False
  if seed is not None:
    env_cfg.seed = seed
  env_cfg.viewer.env_idx = render_env
  if extra_envs is not None:
    env_cfg.viewer.max_extra_envs = extra_envs
  for k, v in (("distance", cam_distance), ("azimuth", cam_azimuth), ("elevation", cam_elevation)):
    if v is not None:
      setattr(env_cfg.viewer, k, v)

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=None if no_video else "rgb_array")
  render = (lambda: None) if no_video else env.render
  vec_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

  runner_cls = load_runner_cls(task) or MjlabOnPolicyRunner
  runner = runner_cls(vec_env, asdict(agent_cfg), device=device)
  runner.load(checkpoint_file, load_cfg={"actor": True}, strict=True, map_location=device)
  policy = runner.get_inference_policy(device=device)

  command = cast(MotionCommand, env.command_manager.get_term("motion"))
  if cross_file:
    _use_recorded_crosses(command, env, cross_file, position=not cross_no_position)
  if goal_cam and hasattr(command, "goal_center_m"):
    import math

    import mujoco

    cam = env._offline_renderer._cam
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    mid = 0.55 * command.contact_point_m + 0.45 * command.goal_center_m + env.scene.env_origins[render_env]
    cam.lookat[:] = [float(mid[0]), float(mid[1]), 0.9]
    gd = command.goal_dir
    cam.azimuth = math.degrees(math.atan2(float(gd[1]), float(gd[0]))) + 90.0  # side-on
    cam.elevation = cam_elevation if cam_elevation is not None else -12.0
    cam.distance = cam_distance if cam_distance is not None else 9.0
  acc: dict[str, list[torch.Tensor]] = {
    k: [] for k in ("mpkpe", "r_mpkpe", "joint_vel_error", "ee_pos_error", "ee_ori_error")
  }
  actives: list[torch.Tensor] = []
  done_envs = torch.zeros(num_envs, dtype=torch.bool, device=device)
  success = torch.zeros(num_envs, dtype=torch.bool, device=device)
  env0_done = False  # (the rendered env, render_env)
  frames = [render()]
  qpos = [env.sim.data.qpos[render_env].detach().cpu().clone()]
  has_ball = hasattr(command, "kicked")
  kick_any = torch.zeros(num_envs, dtype=torch.bool, device=device)
  goal_speed_max = torch.zeros(num_envs, device=device)
  goals = torch.zeros(num_envs, dtype=torch.bool, device=device)
  on_target = torch.zeros(num_envs, dtype=torch.bool, device=device)
  conceded = torch.zeros(num_envs, dtype=torch.bool, device=device)  # keeper task

  obs = vec_env.get_observations()
  while not done_envs.all():
    ref = SimpleNamespace(
      num_envs=command.num_envs,
      device=command.device,
      cfg=command.cfg,
      body_pos_w=command.body_pos_w.clone(),
      body_pos_relative_w=command.body_pos_relative_w.clone(),
      body_quat_relative_w=command.body_quat_relative_w.clone(),
      joint_vel=command.joint_vel.clone(),
    )
    with torch.no_grad():
      obs, _, dones, _ = vec_env.step(policy(obs))
    ref.robot_body_pos_w = command.robot_body_pos_w
    ref.robot_body_quat_w = command.robot_body_quat_w
    ref.robot_joint_vel = command.robot_joint_vel
    r = cast(MotionCommand, ref)

    active = ~done_envs
    actives.append(active.float())
    acc["mpkpe"].append(torch.where(active, compute_mpkpe(r), 0.0))
    acc["r_mpkpe"].append(torch.where(active, compute_root_relative_mpkpe(r), 0.0))
    acc["joint_vel_error"].append(torch.where(active, compute_joint_velocity_error(r), 0.0))
    acc["ee_pos_error"].append(
      torch.where(active, compute_ee_position_error(r, ee_body_names), 0.0)
    )
    acc["ee_ori_error"].append(
      torch.where(active, compute_ee_orientation_error(r, ee_body_names), 0.0)
    )

    if has_ball:  # any strike in the window, over all kick cycles of the episode
      first = ~done_envs & (command.time_steps > 0)
      kick_any |= command.kicked & first
      goal_speed_max = torch.where(first & command.kicked,
                                   torch.maximum(goal_speed_max, command.ball_goal_speed()), goal_speed_max)
      if hasattr(command, "scored"):
        goals |= command.scored & ~done_envs
        on_target |= (command.metrics["shot_on_target"] > 0) & ~done_envs
      if hasattr(command, "conceded"):
        conceded |= command.conceded & ~done_envs
    terminated = env.termination_manager.terminated
    truncated = env.termination_manager.time_outs
    newly_done = dones.bool() & ~done_envs
    success |= newly_done & truncated & ~terminated
    done_envs |= newly_done

    if not env0_done:
      if bool(newly_done[render_env]):
        env0_done = True  # don't render the post-reset frame
      else:
        frames.append(render())
        qpos.append(env.sim.data.qpos[render_env].detach().cpu().clone())

  steps = torch.stack(actives).sum(0).clamp(min=1)
  metrics = {k: (torch.stack(v).sum(0) / steps).mean().item() for k, v in acc.items()}
  metrics = {"success_rate": success.float().mean().item(), **metrics}
  if has_ball:
    metrics["kick_contact_rate"] = kick_any.float().mean().item()
    metrics["ball_goal_speed_max_mean"] = torch.nanmean(goal_speed_max).item()
    metrics["nan_envs"] = int(torch.isnan(goal_speed_max).sum().item())
    if single_kick:
      metrics["goal_rate"] = goals.float().mean().item()
      metrics["on_target_rate"] = on_target.float().mean().item()
      metrics["goal_rate_given_strike"] = (goals & kick_any).float().sum().item() / max(kick_any.sum().item(), 1)
      metrics["render_env_goal"] = bool(goals[render_env])
      metrics["scoring_envs"] = torch.nonzero(goals).flatten().tolist()[:50]
  if hasattr(command, "conceded"):  # keeper: touched the shot and it stayed out of the net
    saved = kick_any & ~conceded
    metrics["save_rate"] = saved.float().mean().item()
    metrics["conceded_rate"] = conceded.float().mean().item()
    metrics["saved_envs"] = torch.nonzero(saved & success).flatten().tolist()[:50]
  metrics["env0_success"] = bool(success[0])
  metrics["env0_frames"] = len(frames)

  fps = round(1.0 / env.step_dt)
  if not no_video:
    mediapy.write_video(out / "rollout.mp4", frames, fps=fps)
  if dump_states:
    import mujoco
    import numpy as np

    mujoco.mj_saveModel(env.sim.mj_model, str(out / "model.mjb"), None)
    extra = {}
    for k in ("contact_point_m", "goal_center_m", "goal_dir"):
      if hasattr(command, k):
        extra[k] = torch.as_tensor(getattr(command, k)).detach().cpu().numpy()
    if hasattr(command, "launch_pos"):  # ball launch state of the rendered env (joint cross + kick renders)
      extra["t_contact"] = np.array(command.t_contact)
      extra["launch_time"] = command.launch_time[render_env].detach().cpu().numpy()
      extra["launch_pos"] = (command.launch_pos[render_env] - env.scene.env_origins[render_env]).detach().cpu().numpy()
      extra["launch_vel"] = command.launch_vel[render_env].detach().cpu().numpy()
      extra["cross_from_deg"] = np.array(command.cfg.cross_from_deg)
    np.savez(out / "states.npz", qpos=torch.stack(qpos).numpy(), dt=env.step_dt,
             env_origin=env.scene.env_origins[render_env].cpu().numpy(), **extra)
  (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
  for k, v in metrics.items():
    print(f"  {k}: {v}")
  print(f"[eval_render_local] wrote {out} (rollout.mp4/metrics.json{'/states.npz' if dump_states else ''})")
  vec_env.close()


if __name__ == "__main__":
  tyro.cli(main)
