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

    n = self.num_envs
    self.launch_pos = torch.zeros(n, 3, device=self.device)
    self.launch_vel = torch.zeros(n, 3, device=self.device)
    self.launch_time = torch.zeros(n, device=self.device)  # motion time of launch
    self.kicked = torch.zeros(n, dtype=torch.bool, device=self.device)
    self.metrics["kick_contact"] = torch.zeros(n, device=self.device)
    self.metrics["ball_goal_speed"] = torch.zeros(n, device=self.device)
    print(f"[KickBallMotionCommand] kick foot {self.kick_body_name}, contact step "
          f"{self.contact_step} ({self.t_contact:.3f} s), contact point {self.contact_point_m.tolist()}")

  # ----------------------------------------------------------------- ball state
  def motion_time(self) -> torch.Tensor:
    return self.time_steps.float() * self._env.step_dt

  def _sample_cross(self, env_ids: torch.Tensor) -> None:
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

  def _resample_command(self, env_ids: torch.Tensor):
    super()._resample_command(env_ids)
    self._sample_cross(env_ids)
    self._write_ball(env_ids)

  def reset_to_frame(self, env_ids: torch.Tensor, frame: int) -> None:
    super().reset_to_frame(env_ids, frame)
    self._sample_cross(env_ids)
    self._write_ball(env_ids)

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


def ball_body_contact(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Ball touching anything on the robot other than the feet (hands, head, torso...)."""
  sensor: ContactSensor = env.scene[sensor_name]
  return (sensor.data.found > 0).flatten(1).any(dim=1).float()
