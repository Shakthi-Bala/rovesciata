"""MDP pieces for the bicycle-kick-with-ball task (Stage 3), built on mjlab's tracking task.

KickBallMotionCommand extends mjlab's MotionCommand: every time the motion is (re)started at
some phase (episode reset, adaptive-sampling restart, wrap-around at the motion end) the ball
is written onto a ballistic "cross" that reaches the reference kicking foot exactly at the
contact frame (the frame where that foot is highest, i.e. the overhead strike). The cross is
launched from the kicker's front-right, as Carvajal's was, and the goal lies behind the
kicker's facing direction at contact (overhead kick).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg
from mjlab.tasks.tracking.mdp.rewards import _get_body_indexes
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, sample_uniform

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.sensor import ContactSensor

GRAVITY = torch.tensor([0.0, 0.0, -9.81])


class KickBallMotionCommand(MotionCommand):
  cfg: KickBallMotionCommandCfg

  def __init__(self, cfg: KickBallMotionCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.ball: Entity = env.scene[cfg.ball_name]
    dt = env.step_dt
    self.g = GRAVITY.to(self.device)

    # Kicking foot = the foot that gets highest; contact frame = when it is highest.
    foot_ids = [self.robot.body_names.index(n) for n in cfg.foot_body_names]
    foot_z = self.motion._body_pos_w[:, foot_ids, 2]  # [T, 2]
    k = int(torch.argmax(foot_z.max(dim=0).values))
    self.kick_body_name = cfg.foot_body_names[k]
    self.kick_body_idx = foot_ids[k]
    self.contact_step = int(torch.argmax(foot_z[:, k]))
    self.t_contact = self.contact_step * dt
    self.contact_point_m = self.motion._body_pos_w[self.contact_step, self.kick_body_idx].clone()

    # Heading at contact (torso yaw) -> forward f; goal is behind (-f); cross from front-right.
    torso_idx = self.robot.body_names.index(cfg.anchor_body_name)
    fwd = quat_apply(
      self.motion._body_quat_w[self.contact_step, torso_idx][None],
      torch.tensor([[1.0, 0.0, 0.0]], device=self.device),
    )[0]
    fwd[2] = 0.0
    self.fwd = fwd / fwd.norm().clamp(min=1e-6)
    self.goal_dir = -self.fwd

    # Goal: line centre `goal_distance` behind the strike point (ground level), mouth spans
    # +-goal_half_width along `goal_lat`, 0..goal_height in z.
    self.goal_lat = torch.stack([-self.goal_dir[1], self.goal_dir[0], torch.zeros_like(self.goal_dir[0])])
    self.goal_center_m = self.contact_point_m.clone()
    self.goal_center_m[2] = 0.0
    self.goal_center_m += self.goal_dir * cfg.goal_distance
    self.goal_entity: Entity | None = env.scene[cfg.goal_name] if cfg.goal_name in env.scene.entities else None

    n = self.num_envs
    self.scored = torch.zeros(n, dtype=torch.bool, device=self.device)
    self.launch_pos = torch.zeros(n, 3, device=self.device)
    self.launch_vel = torch.zeros(n, 3, device=self.device)
    self.launch_time = torch.zeros(n, device=self.device)  # motion time of launch
    self.kicked = torch.zeros(n, dtype=torch.bool, device=self.device)
    self.metrics["kick_contact"] = torch.zeros(n, device=self.device)
    self.metrics["ball_goal_speed"] = torch.zeros(n, device=self.device)
    self.metrics["shot_on_target"] = torch.zeros(n, device=self.device)
    self.metrics["goal_scored"] = torch.zeros(n, device=self.device)
    self.shift_target = torch.zeros(n, 3, device=self.device)
    self.shift_t0 = torch.zeros(n, device=self.device)
    self._recorded = self._load_recorded_crosses(cfg.cross_file, cfg.cross_reposition) if cfg.cross_file else None
    print(f"[KickBallMotionCommand] kick foot {self.kick_body_name}, contact step "
          f"{self.contact_step} ({self.t_contact:.3f} s), contact point {self.contact_point_m.tolist()}")

  # ----------------------------------------------------------------- ball state
  def motion_time(self) -> torch.Tensor:
    return self.time_steps.float() * self._env.step_dt

  def _load_recorded_crosses(self, path: str, reposition: bool):
    """Crosses delivered by the crosser policy (tools/eval_cross.py crosses.npz): ball state 0.1 s
    after Carvajal's strike, relative to his delivery target. Rotated so the delivery direction
    matches this task's crosses (from the kicker's front-right); with `reposition` the kicker
    reads the cross - its strike point is moved to where the ball comes down through strike
    height - and timing puts the ball there at the contact frame."""
    import numpy as np

    d = np.load(path)
    dev = self.device
    pos = torch.tensor(d["pos_rel"], device=dev, dtype=torch.float32)
    vel = torch.tensor(d["vel"], device=dev, dtype=torch.float32)
    remaining = torch.tensor(d["arrive"] - float(d["t_after"]), device=dev, dtype=torch.float32)
    dc = torch.tensor(d["target_dir"], device=dev, dtype=torch.float32)
    f = self.fwd
    r = torch.stack([f[1], -f[0], torch.zeros_like(f[0])])
    az = math.radians(self.cfg.cross_from_deg)
    uk = -(math.cos(az) * f + math.sin(az) * r)
    yaw = math.atan2(float(uk[1]), float(uk[0])) - math.atan2(float(dc[1]), float(dc[0]))
    c, s_ = math.cos(yaw), math.sin(yaw)
    R = torch.tensor([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]], device=dev)
    pos, vel = pos @ R.T, vel @ R.T
    shift = torch.zeros_like(pos)
    if reposition or self.cfg.adaptive_runup:
      a = 4.905
      disc = vel[:, 2] ** 2 + 4 * a * pos[:, 2]
      ok = disc >= 0
      t_h = torch.where(ok, (vel[:, 2] + disc.clamp(min=0.0).sqrt()) / (2 * a), remaining)
      p_h = pos + vel * t_h[:, None] + 0.5 * self.g * t_h[:, None] ** 2
      p_h = torch.where(ok[:, None], p_h, torch.zeros_like(p_h))
      remaining = torch.where(ok, t_h, remaining)
      if self.cfg.adaptive_runup:  # ball path unchanged; the kicker runs to where it comes down
        shift[:, :2] = p_h[:, :2]
        n = shift.norm(dim=-1, keepdim=True)
        shift = shift * (n.clamp(max=self.cfg.runup_max_shift) / n.clamp(min=1e-6))
      else:
        pos = pos - p_h
    print(f"[KickBallMotionCommand] {len(pos)} recorded crosses from {path} (p={self.cfg.cross_file_prob})")
    if self.cfg.adaptive_runup:
      print(f"[KickBallMotionCommand] adaptive run-up: median shift {float(shift.norm(dim=-1).median()):.2f} m")
    return pos, vel, remaining, shift

  def _sample_cross(self, env_ids: torch.Tensor) -> None:
    self._sample_scripted_cross(env_ids)
    if self._recorded is None or not len(env_ids):
      return
    pos, vel, remaining, shift = self._recorded
    self.shift_target[env_ids] = 0.0
    use = torch.rand(len(env_ids), device=self.device) < self.cfg.cross_file_prob
    if not use.any():
      return
    ids = env_ids[use]
    j = torch.randint(0, len(pos), (len(ids),), device=self.device)
    origin = self._env.scene.env_origins[ids]
    self.launch_pos[ids] = pos[j] + self.contact_point_m[None] + origin
    self.launch_vel[ids] = vel[j]
    self.launch_time[ids] = self.t_contact - remaining[j]
    lo, hi = self.cfg.runup_shift_scale
    scale = lo + (hi - lo) * torch.rand(len(ids), device=self.device)  # small corrections first
    self.shift_target[ids] = shift[j] * scale[:, None]
    # the kicker reads the cross once it has been in the air `runup_react_s` (ball state = 0.1 s
    # after Carvajal's strike = launch_time) and bends its run-up onto the ball path by the strike
    self.shift_t0[ids] = (self.launch_time[ids] + self.cfg.runup_react_s - 0.1).clamp(min=0.0, max=self.t_contact - 0.3)

  def _sample_scripted_cross(self, env_ids: torch.Tensor) -> None:
    m = len(env_ids)
    c = self.cfg
    origin = self._env.scene.env_origins[env_ids]
    target = self.contact_point_m[None].repeat(m, 1) + origin
    target += sample_uniform(-c.target_jitter, c.target_jitter, (m, 3), device=self.device)
    az = math.radians(c.cross_from_deg) + sample_uniform(
      -math.radians(c.cross_az_jitter_deg), math.radians(c.cross_az_jitter_deg), (m,), device=self.device
    )
    # rotate forward towards the kicker's right by az (z up: right = (f_y, -f_x))
    f, r = self.fwd, torch.stack([self.fwd[1], -self.fwd[0], torch.zeros_like(self.fwd[0])])
    dir_h = torch.cos(az)[:, None] * f[None] + torch.sin(az)[:, None] * r[None]
    dist = sample_uniform(c.cross_dist[0], c.cross_dist[1], (m,), device=self.device)
    launch = target + dir_h * dist[:, None]
    launch[:, 2] = origin[:, 2] + c.launch_height
    T = torch.clamp(
      sample_uniform(c.flight_time[0], c.flight_time[1], (m,), device=self.device),
      min=self.t_contact + 0.05,  # launch before the motion starts -> never underground
    )
    self.launch_pos[env_ids] = launch
    self.launch_vel[env_ids] = (target - launch - 0.5 * self.g * T[:, None] ** 2) / T[:, None]
    self.launch_time[env_ids] = self.t_contact - T

  def _write_ball(self, env_ids: torch.Tensor) -> None:
    tau = (self.motion_time()[env_ids] - self.launch_time[env_ids])[:, None]
    pos = self.launch_pos[env_ids] + self.launch_vel[env_ids] * tau + 0.5 * self.g * tau**2
    vel = self.launch_vel[env_ids] + self.g * tau
    # Past the strike window the cross is over: park the ball out of play.
    late = self.motion_time()[env_ids] > self.t_contact + self.cfg.contact_window_s
    park = self._env.scene.env_origins[env_ids] + torch.tensor(
      [30.0, 30.0, self.cfg.ball_radius], device=self.device)
    pos = torch.where(late[:, None], park, pos)
    vel = torch.where(late[:, None], torch.zeros_like(vel), vel)
    quat = torch.zeros(len(env_ids), 4, device=self.device)
    quat[:, 0] = 1.0
    state = torch.cat([pos, quat, vel, torch.zeros_like(vel)], dim=-1)
    self.ball.write_root_state_to_sim(state, env_ids=env_ids)
    self.kicked[env_ids] = False
    self.scored[env_ids] = False
    if self.goal_entity is not None:
      yaw = math.atan2(float(self.goal_dir[1]), float(self.goal_dir[0]))
      gq = torch.tensor([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)], device=self.device)
      gpos = self.goal_center_m[None] + self._env.scene.env_origins[env_ids]
      gstate = torch.cat([gpos, gq[None].repeat(len(env_ids), 1), torch.zeros(len(env_ids), 6, device=self.device)], -1)
      self.goal_entity.write_root_state_to_sim(gstate, env_ids=env_ids)

  def _adaptive_sampling(self, env_ids: torch.Tensor):
    super()._adaptive_sampling(env_ids)
    # Bias episode starts toward the get-up: with prob getup_bias_prob, start uniformly between
    # getup_start_s and the end. The combined policy survived the landing but stayed lying flat
    # while the reference stood up; adaptive sampling alone rarely started episodes there.
    p = self.cfg.getup_bias_prob
    if p > 0 and len(env_ids):
      lo = min(int(self.cfg.getup_start_s / self._env.step_dt), self.motion.time_step_total - 2)
      pick = torch.rand(len(env_ids), device=self.device) < p
      if pick.any():
        ids = env_ids[pick]
        self.time_steps[ids] = torch.randint(lo, self.motion.time_step_total - 1, (len(ids),), device=self.device)

  def _resample_command(self, env_ids: torch.Tensor):
    self._sample_cross(env_ids)  # first: the reference shift must be set before the RSI write
    super()._resample_command(env_ids)
    self._write_ball(env_ids)

  def reset_to_frame(self, env_ids: torch.Tensor, frame: int) -> None:
    self._sample_cross(env_ids)
    super().reset_to_frame(env_ids, frame)
    self._write_ball(env_ids)

  # ---------------------------------------------------- adaptive run-up (reference shift)
  def _ref_shift(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-env xy shift of the whole reference motion, ramped (smoothstep) from shift_t0 to the
    strike and held afterwards, and its velocity."""
    t = self.motion_time()
    span = (self.t_contact - self.shift_t0).clamp(min=0.05)
    u = ((t - self.shift_t0) / span).clamp(0.0, 1.0)
    s = u * u * (3 - 2 * u)
    ds = torch.where((u > 0) & (u < 1), 6 * u * (1 - u) / span, torch.zeros_like(u))
    return self.shift_target * s[:, None], self.shift_target * ds[:, None]

  @property
  def body_pos_w(self) -> torch.Tensor:
    return super().body_pos_w + self._ref_shift()[0][:, None, :]

  @property
  def anchor_pos_w(self) -> torch.Tensor:
    return super().anchor_pos_w + self._ref_shift()[0]

  @property
  def body_lin_vel_w(self) -> torch.Tensor:
    return super().body_lin_vel_w + self._ref_shift()[1][:, None, :]

  @property
  def anchor_lin_vel_w(self) -> torch.Tensor:
    return super().anchor_lin_vel_w + self._ref_shift()[1]

  def _update_command(self, env_ids: torch.Tensor | None = None):
    if not self.cfg.hold_at_end:
      return super()._update_command(env_ids)
    # Single-kick mode: freeze the reference on its last frame instead of wrapping, so the
    # ball (not relaunched) can finish its flight to the goal.
    if env_ids is None:
      self.time_steps += 1
    else:
      self.time_steps[env_ids] += 1
    self.time_steps.clamp_(max=self.motion.time_step_total - 1)
    if self._pending_forward:
      self._pending_forward = False
      self._env.sim.forward()
    self.update_relative_body_poses()

  def ball_in_goal_frame(self) -> torch.Tensor:
    """Ball centre in goal coordinates: [depth past the goal line, lateral, height]."""
    rel = self.ball.data.root_link_pos_w - (self.goal_center_m[None] + self._env.scene.env_origins)
    return torch.stack([(rel * self.goal_dir).sum(-1), (rel * self.goal_lat).sum(-1), rel[:, 2]], -1)

  def predict_goal_line(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Ballistic prediction (gravity + up to 2 ground bounces, e=0.6) of where the ball crosses
    the goal line. Returns (miss distance to the goal mouth [m], reaches_line bool)."""
    c = self.cfg
    pos = self.ball.data.root_link_pos_w - (self.goal_center_m[None] + self._env.scene.env_origins)
    vel = self.ball.data.root_link_lin_vel_w.clone()
    d = (pos * self.goal_dir).sum(-1)  # negative: in front of the goal line
    vd = (vel * self.goal_dir).sum(-1)
    reaches = vd > 0.5
    t_line = (-d / vd.clamp(min=0.5)).clamp(min=0.0, max=5.0)
    z, vz = pos[:, 2], vel[:, 2]
    t_left, r = t_line.clone(), c.ball_radius
    for _ in range(3):  # piecewise flight between bounces
      disc = vz**2 + 2 * 9.81 * (z - r).clamp(min=0.0)
      t_hit = (vz + disc.sqrt()) / 9.81
      bounce = t_hit < t_left
      tt = torch.where(bounce, t_hit, t_left)
      z_new = z + vz * tt - 4.905 * tt**2
      vz_new = vz - 9.81 * tt
      z = torch.where(bounce, torch.full_like(z, r), z_new)
      vz = torch.where(bounce, -0.6 * vz_new, vz_new)
      t_left = torch.where(bounce, t_left - tt, torch.zeros_like(t_left))
    lat = (pos * self.goal_lat).sum(-1) + (vel * self.goal_lat).sum(-1) * t_line
    out_lat = (lat.abs() - (c.goal_half_width - r)).clamp(min=0.0)
    out_z = torch.maximum((z - (c.goal_height - r)).clamp(min=0.0), (r - z).clamp(min=0.0))
    return torch.sqrt(out_lat**2 + out_z**2), reaches

  # ------------------------------------------------------------ kick bookkeeping
  def in_contact_window(self) -> torch.Tensor:
    return (self.motion_time() - self.t_contact).abs() <= self.cfg.contact_window_s

  def foot_ball_contact(self) -> torch.Tensor:
    sensor: ContactSensor = self._env.scene[self.cfg.kick_sensor_name]
    return (sensor.data.found > 0).flatten(1).any(dim=1)

  def ball_goal_speed(self) -> torch.Tensor:
    v = self.ball.data.root_link_lin_vel_w
    return (v[:, :2] * self.goal_dir[None, :2]).sum(-1)

  def _update_metrics(self):
    super()._update_metrics()
    self.kicked |= self.foot_ball_contact() & self.in_contact_window()
    self.metrics["kick_contact"] = self.kicked.float()
    self.metrics["ball_goal_speed"] = torch.where(
      self.kicked, self.ball_goal_speed(), torch.zeros(self.num_envs, device=self.device))
    miss, reaches = self.predict_goal_line()
    self.metrics["shot_on_target"] = (self.kicked & reaches & (miss < 1e-3)).float()
    g = self.ball_in_goal_frame()  # simulated goal: crosses the line inside the mouth
    inside = (g[:, 0] > self.cfg.ball_radius) & (g[:, 0] < self.cfg.goal_depth) & (g[:, 1].abs() < self.cfg.goal_half_width) \
      & (g[:, 2] < self.cfg.goal_height)
    self.scored |= self.kicked & inside
    self.metrics["goal_scored"] = self.scored.float()


@dataclass(kw_only=True)
class KickBallMotionCommandCfg(MotionCommandCfg):
  ball_name: str = "ball"
  ball_radius: float = 0.11
  kick_sensor_name: str = "ball_kick_foot"
  foot_body_names: tuple[str, str] = ("left_ankle_roll_link", "right_ankle_roll_link")
  contact_window_s: float = 0.12
  # Cross: launched from the kicker's front-right (deg from forward toward the right).
  cross_from_deg: float = 60.0
  cross_az_jitter_deg: float = 15.0
  cross_dist: tuple[float, float] = (8.0, 12.0)
  flight_time: tuple[float, float] = (1.0, 1.3)
  launch_height: float = 0.3
  target_jitter: float = 0.04
  # Goal (FIFA: 7.32 x 2.44 m), behind the kicker as in Turin.
  goal_name: str = "goal"
  goal_distance: float = 11.0
  goal_half_width: float = 3.66
  goal_height: float = 2.44
  goal_depth: float = 2.0  # net depth; ball anywhere past the line inside the net = goal
  hold_at_end: bool = False  # single-kick evaluation: no wrap/relaunch, ball flies to the goal
  getup_bias_prob: float = 0.0  # fraction of resets started in [getup_start_s, end] (landing task)
  getup_start_s: float = 1.33  # touchdown of the stitched kick -> landing -> get-up motion
  cross_file: str | None = None  # crosses delivered by the crosser policy (tools/eval_cross.py)
  cross_file_prob: float = 1.0  # fraction of resets that use a recorded cross
  cross_reposition: bool = True  # kicker moves its strike point onto the recorded ball path
  adaptive_runup: bool = False  # instead: kicker starts at its spot and bends its run-up onto the path
  runup_react_s: float = 0.15  # cross flight time before the kicker reacts
  runup_max_shift: float = 2.5
  runup_shift_scale: tuple[float, float] = (1.0, 1.0)  # training: random fraction of the needed shift

  def build(self, env: ManagerBasedRlEnv) -> KickBallMotionCommand:
    return KickBallMotionCommand(self, env)


# ------------------------------------------------------------------ observations
def ball_pos_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  cmd: KickBallMotionCommand = env.command_manager.get_term(command_name)
  rel = cmd.ball.data.root_link_pos_w - cmd.robot_anchor_pos_w
  return quat_apply_inverse(cmd.robot_anchor_quat_w, rel)


def ball_vel_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  cmd: KickBallMotionCommand = env.command_manager.get_term(command_name)
  return quat_apply_inverse(cmd.robot_anchor_quat_w, cmd.ball.data.root_link_lin_vel_w)


def time_to_contact(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  cmd: KickBallMotionCommand = env.command_manager.get_term(command_name)
  return (cmd.t_contact - cmd.motion_time())[:, None]


# ----------------------------------------------------------------------- rewards
def runup_follow(env: ManagerBasedRlEnv, command_name: str, std: float) -> torch.Tensor:
  """Wide-basin horizontal tracking of the (shifted) reference anchor. The stock global position
  reward (std 0.3 m, w0.5) is ~0 at the 1-1.5 m run-up corrections, so ball20 ignored them."""
  cmd: KickBallMotionCommand = env.command_manager.get_term(command_name)
  e = (cmd.robot_anchor_pos_w[:, :2] - cmd.anchor_pos_w[:, :2]).norm(dim=-1)
  return torch.exp(-((e / std) ** 2))


def kick_foot_contact(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """1 while the kicking foot touches the ball inside the strike window."""
  cmd: KickBallMotionCommand = env.command_manager.get_term(command_name)
  return (cmd.foot_ball_contact() & cmd.in_contact_window()).float()


def kick_foot_ball_proximity(env: ManagerBasedRlEnv, command_name: str, std: float,
                             window_s: float) -> torch.Tensor:
  """Dense shaping: exp(-d^2/std^2) of kicking-foot <-> ball-surface distance around the
  strike. The contact reward alone only pays on an exact touch, so near misses taught nothing."""
  cmd: KickBallMotionCommand = env.command_manager.get_term(command_name)
  foot = cmd.robot.data.body_link_pos_w[:, cmd.kick_body_idx]
  d = (torch.norm(cmd.ball.data.root_link_pos_w - foot, dim=-1) - cmd.cfg.ball_radius).clamp(min=0.0)
  near = (cmd.motion_time() - cmd.t_contact).abs() <= window_s
  return torch.where(near, torch.exp(-(d / std) ** 2), torch.zeros_like(d))


def ball_toward_goal(env: ManagerBasedRlEnv, command_name: str, target_speed: float,
                     duration_s: float) -> torch.Tensor:
  """After a kick, reward ball speed toward the goal (behind the kicker), capped at target."""
  cmd: KickBallMotionCommand = env.command_manager.get_term(command_name)
  t = cmd.motion_time()
  active = cmd.kicked & (t >= cmd.t_contact - cmd.cfg.contact_window_s) & (t <= cmd.t_contact + duration_s)
  speed = cmd.ball_goal_speed().clamp(min=0.0, max=target_speed) / target_speed
  return torch.where(active, speed, torch.zeros_like(speed))


def shot_on_target(env: ManagerBasedRlEnv, command_name: str, std: float,
                   duration_s: float) -> torch.Tensor:
  """After a kick: exp(-(miss/std)^2) of the predicted goal-line crossing vs the goal mouth
  (1 inside the posts and under the bar)."""
  cmd: KickBallMotionCommand = env.command_manager.get_term(command_name)
  t = cmd.motion_time()
  active = cmd.kicked & (t <= cmd.t_contact + duration_s)
  miss, reaches = cmd.predict_goal_line()
  r = torch.exp(-(miss / std) ** 2) * reaches.float()
  return torch.where(active, r, torch.zeros_like(r))


def shot_power_on_target(env: ManagerBasedRlEnv, command_name: str, std: float, target_speed: float,
                         duration_s: float) -> torch.Tensor:
  """Ball speed toward goal (capped at target) x on-target score: hard AND aimed."""
  cmd: KickBallMotionCommand = env.command_manager.get_term(command_name)
  aim = shot_on_target(env, command_name, std, duration_s)
  speed = cmd.ball_goal_speed().clamp(min=0.0, max=target_speed) / target_speed
  return aim * speed


def ball_body_contact(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Ball touching anything on the robot other than the feet (hands, head, torso...)."""
  sensor: ContactSensor = env.scene[sensor_name]
  return (sensor.data.found > 0).flatten(1).any(dim=1).float()


# ------------------------------------------------------------------ joint guard
# The ball rewards (contact, proximity, power: up to ~15/step at the strike) outweigh pose
# tracking (~5/step), and the policy learned to spin the kicking thigh ~145 deg with hip yaw
# (reference <= 0.4 rad) to reach the ball, so the knee visibly bent "backwards". Guard the
# hip joints against straying far from the reference.
_JOINT_IDS: dict = {}


def _joint_dev(env: ManagerBasedRlEnv, command_name: str, joint_names: tuple[str, ...]) -> torch.Tensor:
  cmd: KickBallMotionCommand = env.command_manager.get_term(command_name)
  key = (id(cmd), joint_names)
  if key not in _JOINT_IDS:
    _JOINT_IDS[key] = torch.tensor(cmd.robot.find_joints(joint_names, preserve_order=True)[0],
                                   dtype=torch.long, device=cmd.device)
  ids = _JOINT_IDS[key]
  return cmd.robot.data.joint_pos[:, ids] - cmd.joint_pos[:, ids]


def joint_deviation_deadband_l2(env: ManagerBasedRlEnv, command_name: str, joint_names: tuple[str, ...],
                                deadband: float) -> torch.Tensor:
  """Sum over joints of (|q - q_ref| - deadband)_+^2."""
  dev = _joint_dev(env, command_name, joint_names).abs()
  return ((dev - deadband).clamp(min=0.0) ** 2).sum(-1)


def bad_joint_deviation(env: ManagerBasedRlEnv, command_name: str, joint_names: tuple[str, ...],
                        threshold: float) -> torch.Tensor:
  """Terminate when any guarded joint is more than `threshold` rad off the reference."""
  return (_joint_dev(env, command_name, joint_names).abs() > threshold).any(-1)



# --- Get-up: tracking terminations that loosen after touchdown ---------------------------------
# ball13 learned to stand up from the *reference* lying pose, but its own landing pose is flatter,
# so the strict anchor/ee terminations ended every episode at the landing and the get-up from
# the robot's real landing state was never practised. After relax_from_s the thresholds are
# multiplied by a scale that decays linearly from relax_scale back to 1 at the motion's end, so
# the robot must still be standing (tracking) by the end, or it takes the fall penalty.
def _relax_scale(env: ManagerBasedRlEnv, cmd: "KickBallMotionCommand", relax_from_s: float,
                 relax_scale: float) -> torch.Tensor:
  t = cmd.motion_time()
  t_end = (cmd.motion.time_step_total - 1) * env.step_dt
  frac = ((t_end - t) / max(t_end - relax_from_s, 1e-6)).clamp(0.0, 1.0)
  return torch.where(t >= relax_from_s, 1.0 + (relax_scale - 1.0) * frac, torch.ones_like(t))


def relaxed_anchor_pos_z(env: ManagerBasedRlEnv, command_name: str, threshold: float,
                         relax_from_s: float, relax_scale: float) -> torch.Tensor:
  cmd: KickBallMotionCommand = env.command_manager.get_term(command_name)
  err = (cmd.anchor_pos_w[:, 2] - cmd.robot_anchor_pos_w[:, 2]).abs()
  return err > threshold * _relax_scale(env, cmd, relax_from_s, relax_scale)


def relaxed_anchor_ori(env: ManagerBasedRlEnv, command_name: str, threshold: float,
                       relax_from_s: float, relax_scale: float) -> torch.Tensor:
  cmd: KickBallMotionCommand = env.command_manager.get_term(command_name)
  g = cmd.robot.data.gravity_vec_w
  err = (quat_apply_inverse(cmd.anchor_quat_w, g)[:, 2] - quat_apply_inverse(cmd.robot_anchor_quat_w, g)[:, 2]).abs()
  return err > threshold * _relax_scale(env, cmd, relax_from_s, relax_scale)



def relaxed_body_pos_z(env: ManagerBasedRlEnv, command_name: str, threshold: float, body_names: tuple[str, ...],
                       relax_from_s: float, relax_scale: float) -> torch.Tensor:
  cmd: KickBallMotionCommand = env.command_manager.get_term(command_name)
  ids = _get_body_indexes(cmd, body_names)
  err = (cmd.body_pos_relative_w[:, ids, 2] - cmd.robot_body_pos_w[:, ids, 2]).abs()
  return (err > (threshold * _relax_scale(env, cmd, relax_from_s, relax_scale))[:, None]).any(-1)
