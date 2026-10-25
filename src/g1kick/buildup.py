"""Build-up of the goal (docs/full_sequence.md): Vázquez's first-time shot and Buffon's save.

Both robots meet a ball that is already moving, launched so that it reaches the striking body at
the reference's contact frame (as in the bicycle-kick task), but here the ball stays parked out of
play until its launch time: the bicycle-kick crosses were launched before the motion started,
which forces flight times longer than the reference's run-in (a 2 s "shot" at the keeper).

- Vázquez (`FirstTimeShotCommand`): Ronaldo's cut-back comes in from his front-left and is struck
  first time; the crosser's delivery rewards aim it at a point inside the goal (Buffon's save).
- Buffon (`KeeperSaveCommand`): a shot from the field is aimed at his reaching hand at the save
  frame of his dive; rewards for the touch and for pushing the ball's predicted path off target,
  a penalty when it ends up in the net. Diving is a controlled fall, so there is no fall penalty
  and the tracking terminations are loosened from the take-off.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.utils.lab_api.math import quat_apply, sample_uniform

from . import mdp
from .cross import CrossBallMotionCommand, CrossBallMotionCommandCfg, cross_delivery, cross_launch
from .mdp import KickBallMotionCommand, KickBallMotionCommandCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

HAND_BODIES = ("left_wrist_yaw_link", "right_wrist_yaw_link")
ARM_BODIES = ("left_elbow_link", "left_wrist_roll_link", "left_wrist_pitch_link", "left_wrist_yaw_link",
              "right_elbow_link", "right_wrist_roll_link", "right_wrist_pitch_link", "right_wrist_yaw_link")


def _heading(cmd: KickBallMotionCommand, step: int) -> torch.Tensor:
  """Unit horizontal forward of the reference anchor (torso) at `step`."""
  idx = cmd.robot.body_names.index(cmd.cfg.anchor_body_name)
  f = quat_apply(cmd.motion._body_quat_w[step, idx][None], torch.tensor([[1.0, 0.0, 0.0]], device=cmd.device))[0]
  f[2] = 0.0
  return f / f.norm().clamp(min=1e-6)


class _LaunchedBall:
  """Ball launched at launch_time (per env) so that it reaches contact_point_m at t_contact;
  parked out of play before the launch and after the strike window (on resets)."""

  def _sample_cross(self, env_ids: torch.Tensor) -> None:
    m, c = len(env_ids), self.cfg
    if not m:
      return
    origin = self._env.scene.env_origins[env_ids]
    target = self.contact_point_m[None].repeat(m, 1) + origin
    target[:, :2] += sample_uniform(-c.target_jitter, c.target_jitter, (m, 2), device=self.device)
    az = math.radians(c.cross_from_deg) + sample_uniform(
      -math.radians(c.cross_az_jitter_deg), math.radians(c.cross_az_jitter_deg), (m,), device=self.device)
    f = self.fwd
    r = torch.stack([f[1], -f[0], torch.zeros_like(f[0])])  # right of forward
    dir_h = torch.cos(az)[:, None] * f[None] + torch.sin(az)[:, None] * r[None]
    dist = sample_uniform(c.cross_dist[0], c.cross_dist[1], (m,), device=self.device)
    launch = target + dir_h * dist[:, None]
    launch[:, 2] = origin[:, 2] + c.launch_height
    T = sample_uniform(c.flight_time[0], c.flight_time[1], (m,), device=self.device)
    self.launch_pos[env_ids] = launch
    self.launch_vel[env_ids] = (target - launch - 0.5 * self.g * T[:, None] ** 2) / T[:, None]
    self.launch_time[env_ids] = self.t_contact - T
    if self._recorded is not None:  # balls recorded from the previous robot (cfg.cross_file)
      pos, vel, remaining, _ = self._recorded
      use = torch.rand(m, device=self.device) < c.cross_file_prob
      if use.any():
        ids = env_ids[use]
        j = torch.randint(0, len(pos), (len(ids),), device=self.device)
        self.launch_pos[ids] = pos[j] + self.contact_point_m[None] + self._env.scene.env_origins[ids]
        self.launch_vel[ids] = vel[j]
        self.launch_time[ids] = self.t_contact - remaining[j]

  def _write_ball(self, env_ids: torch.Tensor) -> None:
    t = self.motion_time()[env_ids]
    tau = (t - self.launch_time[env_ids])[:, None]
    pos = self.launch_pos[env_ids] + self.launch_vel[env_ids] * tau + 0.5 * self.g * tau**2
    vel = self.launch_vel[env_ids] + self.g * tau
    park = (tau[:, 0] < 0) | (t > self.t_contact + self.cfg.contact_window_s)
    out = self._env.scene.env_origins[env_ids] + torch.tensor([30.0, 30.0, self.cfg.ball_radius], device=self.device)
    pos = torch.where(park[:, None], out, pos)
    vel = torch.where(park[:, None], torch.zeros_like(vel), vel)
    quat = torch.zeros(len(env_ids), 4, device=self.device)
    quat[:, 0] = 1.0
    self.ball.write_root_state_to_sim(torch.cat([pos, quat, vel, torch.zeros_like(vel)], -1), env_ids=env_ids)
    self.kicked[env_ids] = False
    self.scored[env_ids] = False

  def _update_command(self, env_ids: torch.Tensor | None = None):
    KickBallMotionCommand._update_command(self, env_ids)
    launch_step = torch.round(self.launch_time / self._env.step_dt).long()
    ids = torch.nonzero(self.time_steps == launch_step).flatten()
    if len(ids):
      self._write_ball(ids)


class FirstTimeShotCommand(_LaunchedBall, CrossBallMotionCommand):
  cfg: FirstTimeShotCommandCfg

  def __init__(self, cfg: FirstTimeShotCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.fwd = _heading(self, self.contact_step)  # the pass comes from the front-left at the strike
    if cfg.cross_file:  # recorded passes are rotated into this heading: reload with it
      self._recorded = self._load_recorded_crosses(cfg.cross_file, cfg.cross_reposition)


@dataclass(kw_only=True)
class FirstTimeShotCommandCfg(CrossBallMotionCommandCfg):
  # incoming: Ronaldo's cut-back from the byline, front-left of Vázquez
  cross_from_deg: float = -45.0
  cross_az_jitter_deg: float = 15.0
  cross_dist: tuple[float, float] = (12.0, 16.0)
  flight_time: tuple[float, float] = (1.2, 1.6)
  launch_height: float = 0.11
  target_jitter: float = 0.04
  # outgoing: the shot, to Buffon's save point inside the goal
  cross_dist_m: float = 14.0
  target_az_deg: float = 0.0
  target_height: float = 0.6
  flight_time_s: float = 1.0

  def build(self, env: ManagerBasedRlEnv) -> FirstTimeShotCommand:
    return FirstTimeShotCommand(self, env)


class KeeperSaveCommand(_LaunchedBall, KickBallMotionCommand):
  cfg: KeeperSaveCommandCfg

  def __init__(self, cfg: KeeperSaveCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)  # foot_body_names = the hands
    dt = env.step_dt
    hand_ids = [self.robot.body_names.index(n) for n in cfg.foot_body_names]
    self.contact_step = int(round(cfg.save_time_s / dt))
    self.t_contact = self.contact_step * dt
    p = self.motion._body_pos_w[self.contact_step]
    pelvis = p[self.robot.body_names.index(cfg.anchor_body_name)]
    reach = torch.stack([(p[i] - pelvis).norm() for i in hand_ids])
    k = int(torch.argmax(reach))  # the reaching hand (arm extension from the pelvis)
    self.kick_body_name, self.kick_body_idx = cfg.foot_body_names[k], hand_ids[k]
    self.contact_point_m = p[self.kick_body_idx].clone()
    face = int(round(cfg.face_time_s / dt))
    self.fwd = _heading(self, face)  # toward the shooter, before the dive
    if cfg.cross_file:  # recorded shots are rotated into this heading: reload with it
      self._recorded = self._load_recorded_crosses(cfg.cross_file, cfg.cross_reposition)
    self.goal_dir = -self.fwd
    self.goal_lat = torch.stack([-self.goal_dir[1], self.goal_dir[0], torch.zeros_like(self.goal_dir[0])])
    base = self.motion._body_pos_w[face, self.robot.body_names.index(cfg.anchor_body_name)].clone()
    base[2] = 0.0
    self.goal_center_m = base + self.goal_dir * cfg.goal_distance
    self.parry_target_m = None  # where the save should send the ball (Carvajal), pitch frame of this goal
    if cfg.parry_target_pitch is not None:
      px, py = cfg.parry_target_pitch
      self.parry_target_m = self.goal_center_m + px * self.goal_dir + py * self.goal_lat
    self.conceded = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self.metrics["saved"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["conceded"] = torch.zeros(self.num_envs, device=self.device)
    print(f"[KeeperSaveCommand] save hand {self.kick_body_name}, save step {self.contact_step} "
          f"({self.t_contact:.3f} s), hand at {self.contact_point_m.tolist()}, goal centre {self.goal_center_m.tolist()}")

  def _write_ball(self, env_ids: torch.Tensor) -> None:
    super()._write_ball(env_ids)
    self.conceded[env_ids] = False

  def _update_metrics(self):
    super()._update_metrics()
    g = self.ball_in_goal_frame()
    inside = (g[:, 0] > self.cfg.ball_radius) & (g[:, 0] < self.cfg.goal_depth) \
      & (g[:, 1].abs() < self.cfg.goal_half_width) & (g[:, 2] < self.cfg.goal_height)
    self.conceded |= inside & (self.motion_time() > self.launch_time)
    miss, reaches = self.predict_goal_line()
    off = ~(reaches & (miss < 1e-3))
    self.metrics["saved"] = (self.kicked & off & ~self.conceded).float()
    self.metrics["conceded"] = self.conceded.float()


@dataclass(kw_only=True)
class KeeperSaveCommandCfg(KickBallMotionCommandCfg):
  foot_body_names: tuple[str, str] = HAND_BODIES
  kick_sensor_name: str = "ball_save_hand"
  save_time_s: float = 1.5  # reference frame where the reaching hand meets the shot
  face_time_s: float = 1.0  # heading toward the shooter (before the dive)
  goal_name: str = "none"
  goal_distance: float = 1.5  # goal line behind the keeper's set position
  cross_from_deg: float = 0.0  # shot from the front
  cross_az_jitter_deg: float = 8.0
  cross_dist: tuple[float, float] = (11.0, 16.0)
  flight_time: tuple[float, float] = (0.8, 1.1)
  launch_height: float = 0.11
  target_jitter: float = 0.08
  contact_window_s: float = 0.15
  # parry target in this goal's pitch frame (x into the goal from the goal-line centre, so the field
  # is x < 0; y along goal_lat), e.g. Carvajal's strike spot so the save rolls out to him
  parry_target_pitch: tuple[float, float] | None = None

  def build(self, env: ManagerBasedRlEnv) -> KeeperSaveCommand:
    return KeeperSaveCommand(self, env)


class ReceiveCrossCommand(CrossBallMotionCommand):
  """Carvajal crosses the ball Buffon's save sends out to him: a recorded parry (tools/
  record_parries.py), rotated so it arrives from `cross_from_deg` (+- jitter) and placed so it
  reaches his strike point at his strike frame. A rolling ball's path depends on its spin and the
  grass friction, so the ball is set from the recorded path (position, velocity, spin) rather than
  a ballistic formula; the simulation then reproduces the recorded roll."""

  cfg: ReceiveCrossCommandCfg

  def __init__(self, cfg: ReceiveCrossCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    import numpy as np

    self.fwd = _heading(self, self.contact_step)
    d = np.load(cfg.parry_file)
    dev = self.device
    self.path_pos = torch.tensor(d["path_pos"], dtype=torch.float32, device=dev)  # [M, L, 3] rel. arrival
    self.path_vel = torch.tensor(d["path_vel"], dtype=torch.float32, device=dev)
    self.path_angvel = torch.tensor(d["path_angvel"], dtype=torch.float32, device=dev)
    self.lead = int(d["lead_frames"])
    adir = torch.tensor(d["arrive_dir"], dtype=torch.float32, device=dev)
    f = self.fwd
    r = torch.stack([f[1], -f[0], torch.zeros_like(f[0])])
    az = math.radians(cfg.cross_from_deg)
    uk = -(math.cos(az) * f + math.sin(az) * r)  # direction the incoming ball travels
    self.path_yaw = math.atan2(float(uk[1]), float(uk[0])) - torch.atan2(adir[:, 1], adir[:, 0])  # [M]
    n = self.num_envs
    self.path_idx = torch.zeros(n, dtype=torch.long, device=dev)
    self.yaw = torch.zeros(n, device=dev)
    print(f"[ReceiveCrossCommand] {len(self.path_pos)} recorded parries, lead {self.lead * env.step_dt:.2f} s, "
          f"arriving from {cfg.cross_from_deg:.0f} deg +- {cfg.cross_az_jitter_deg:.0f}")

  def _sample_cross(self, env_ids: torch.Tensor) -> None:
    if not len(env_ids):
      return
    if self.cfg.parry_sequential:  # chain evaluation: env i replays parry i mod M, no jitter
      j = env_ids % len(self.path_pos)
    else:
      j = torch.randint(0, len(self.path_pos), (len(env_ids),), device=self.device)
    jit = 0.0 if self.cfg.parry_sequential else math.radians(self.cfg.cross_az_jitter_deg)
    self.path_idx[env_ids] = j
    self.yaw[env_ids] = self.path_yaw[j] + sample_uniform(-jit, jit, (len(env_ids),), device=self.device)
    self.launch_time[env_ids] = self.t_contact - self.lead * self._env.step_dt

  def _rot(self, v: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1], v[:, 2]], -1)

  def _write_ball(self, env_ids: torch.Tensor) -> None:
    dt = self._env.step_dt
    k = torch.round((self.motion_time()[env_ids] - self.launch_time[env_ids]) / dt).long()
    L = self.path_pos.shape[1]
    j = self.path_idx[env_ids]
    kc = k.clamp(0, L - 1)
    yaw = self.yaw[env_ids]
    origin = self._env.scene.env_origins[env_ids]
    pos = self._rot(self.path_pos[j, kc], yaw) + self.contact_point_m[None] + origin
    pos[:, 2] = self.path_pos[j, kc, 2] + origin[:, 2]  # recorded heights are absolute
    vel = self._rot(self.path_vel[j, kc], yaw)
    w = self._rot(self.path_angvel[j, kc], yaw)
    park = (k < 0) | (k >= L)
    out = origin + torch.tensor([30.0, 30.0, self.cfg.ball_radius], device=self.device)
    pos = torch.where(park[:, None], out, pos)
    vel = torch.where(park[:, None], torch.zeros_like(vel), vel)
    w = torch.where(park[:, None], torch.zeros_like(w), w)
    quat = torch.zeros(len(env_ids), 4, device=self.device)
    quat[:, 0] = 1.0
    self.ball.write_root_state_to_sim(torch.cat([pos, quat, vel, w], -1), env_ids=env_ids)
    # launch state for the scene placement (tools/assemble_full_move.py)
    self.launch_pos[env_ids] = pos
    self.launch_vel[env_ids] = vel
    self.kicked[env_ids] = False

  def _update_command(self, env_ids: torch.Tensor | None = None):
    KickBallMotionCommand._update_command(self, env_ids)
    launch_step = torch.round(self.launch_time / self._env.step_dt).long()
    ids = torch.nonzero(self.time_steps == launch_step).flatten()
    if len(ids):
      self._write_ball(ids)


@dataclass(kw_only=True)
class ReceiveCrossCommandCfg(CrossBallMotionCommandCfg):
  parry_file: str = ""
  cross_from_deg: float = -25.0  # the save rolls in from his front-left (full-move scene geometry)
  cross_az_jitter_deg: float = 10.0
  parry_sequential: bool = False

  def build(self, env: ManagerBasedRlEnv) -> ReceiveCrossCommand:
    return ReceiveCrossCommand(self, env)


def g1_receive_cross_env_cfg(play: bool = False, parry_file: str = "", arrive_from_deg: float = -25.0,
                             **kw) -> ManagerBasedRlEnvCfg:
  """Carvajal's cut-back cross (cross10 settings) of the ball rolling out from Buffon's save."""
  from .cross import g1_cross_ball_env_cfg

  cfg = g1_cross_ball_env_cfg(play=play, **kw)
  old = cfg.commands["motion"]
  fields = {k: getattr(old, k) for k in old.__dataclass_fields__}
  fields.update(parry_file=parry_file, cross_from_deg=arrive_from_deg, cross_az_jitter_deg=10.0)
  cfg.commands["motion"] = ReceiveCrossCommandCfg(**fields)
  return cfg


# --------------------------------------------------------------------------- keeper rewards
def keeper_deflect(env: ManagerBasedRlEnv, command_name: str, std: float, duration_s: float) -> torch.Tensor:
  """After the touch: 1 - on-target score of the ball's predicted path (pushed wide/over = 1)."""
  cmd: KeeperSaveCommand = env.command_manager.get_term(command_name)
  t = cmd.motion_time()
  active = cmd.kicked & (t <= cmd.t_contact + duration_s)
  miss, reaches = cmd.predict_goal_line()
  r = 1.0 - torch.exp(-(miss / std) ** 2) * reaches.float()
  return torch.where(active, r, torch.zeros_like(r))


def keeper_parry(env: ManagerBasedRlEnv, command_name: str, v_des: float, side_std: float,
                 duration_s: float) -> torch.Tensor:
  """After the touch: horizontal ball speed toward the parry target (capped at v_des, enough to
  roll there: ~0.8 m/s^2 on grass plus ~15 % per bounce) x a Gaussian on the sideways speed."""
  cmd: KeeperSaveCommand = env.command_manager.get_term(command_name)
  t = cmd.motion_time()
  active = cmd.kicked & (t > cmd.t_contact - cmd.cfg.contact_window_s) & (t <= cmd.t_contact + duration_s)
  to = cmd.parry_target_m[None, :2] + env.scene.env_origins[:, :2] - cmd.ball.data.root_link_pos_w[:, :2]
  u = to / to.norm(dim=-1, keepdim=True).clamp(min=1e-6)
  v = cmd.ball.data.root_link_lin_vel_w[:, :2]
  along = (v * u).sum(-1)
  side = (v - along[:, None] * u).norm(dim=-1)
  r = along.clamp(min=0.0, max=v_des) / v_des * torch.exp(-(side / side_std) ** 2)
  return torch.where(active, r, torch.zeros_like(r))


def keeper_conceded(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  cmd: KeeperSaveCommand = env.command_manager.get_term(command_name)
  return cmd.conceded.float()


# --------------------------------------------------------------------------- env configs
def _ball_env(cfg, sensor_name: str, bodies: tuple[str, ...]):
  from mjlab.entity import EntityCfg
  from mjlab.sensor import ContactMatch, ContactSensorCfg
  from mjlab.utils.noise import UniformNoiseCfg as Unoise

  from .env_cfg import ball_spec

  cfg.scene.entities["ball"] = EntityCfg(spec_fn=ball_spec)
  sensor = ContactSensorCfg(
    name=sensor_name,
    primary=ContactMatch(mode="body", pattern=bodies, entity="robot"),
    secondary=ContactMatch(mode="geom", pattern="ball_geom", entity="ball"),
    fields=("found",), reduce="none", num_slots=1,
  )
  cfg.scene.sensors = tuple(cfg.scene.sensors or ()) + (sensor,)
  cfg.sim.nconmax = 45
  actor, critic = cfg.observations["actor"].terms, cfg.observations["critic"].terms
  actor["ball_pos_b"] = ObservationTermCfg(func=mdp.ball_pos_b, params={"command_name": "motion"},
                                           noise=Unoise(n_min=-0.03, n_max=0.03))
  actor["ball_vel_b"] = ObservationTermCfg(func=mdp.ball_vel_b, params={"command_name": "motion"},
                                           noise=Unoise(n_min=-0.2, n_max=0.2))
  critic["ball_pos_b"] = ObservationTermCfg(func=mdp.ball_pos_b, params={"command_name": "motion"})
  critic["ball_vel_b"] = ObservationTermCfg(func=mdp.ball_vel_b, params={"command_name": "motion"})
  critic["time_to_contact"] = ObservationTermCfg(func=mdp.time_to_contact, params={"command_name": "motion"})


def _relax(cfg, relax_from_s: float, scale: float):
  terms = cfg.terminations
  relax = {"command_name": "motion", "relax_from_s": relax_from_s, "relax_scale": scale}
  terms["anchor_pos"].func = mdp.relaxed_anchor_pos_z
  terms["anchor_pos"].params = {**relax, "threshold": terms["anchor_pos"].params["threshold"]}
  terms["anchor_ori"].func = mdp.relaxed_anchor_ori
  terms["anchor_ori"].params = {**relax, "threshold": terms["anchor_ori"].params["threshold"]}
  p = terms["ee_body_pos"].params
  terms["ee_body_pos"].func = mdp.relaxed_body_pos_z
  terms["ee_body_pos"].params = {**relax, "threshold": p["threshold"], "body_names": p["body_names"]}


def g1_first_time_shot_env_cfg(play: bool = False, fall_penalty: float = 200.0, relax_after_s: float | None = None,
                               strike: tuple[float, float, float, float] = (5.0, 6.0, 0.25, 0.2),
                               **cmd_kw) -> ManagerBasedRlEnvCfg:
  """Vázquez. strike: (contact weight, proximity weight, proximity std, proximity window).
  cmd_kw override FirstTimeShotCommandCfg fields (incoming pass / shot target / recorded passes)."""
  from mjlab.envs.mdp.rewards import is_terminated
  from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg

  cfg = unitree_g1_flat_tracking_env_cfg(play=play)
  _ball_env(cfg, "ball_kick_foot", ("left_ankle_roll_link", "right_ankle_roll_link"))
  old = cfg.commands["motion"]
  fields = {k: getattr(old, k) for k in old.__dataclass_fields__}
  cfg.commands["motion"] = FirstTimeShotCommandCfg(**fields, contact_window_s=0.1, **cmd_kw)
  R = cfg.rewards
  R["kick_foot_contact"] = RewardTermCfg(func=mdp.kick_foot_contact, weight=strike[0], params={"command_name": "motion"})
  R["kick_foot_ball_proximity"] = RewardTermCfg(
    func=mdp.kick_foot_ball_proximity, weight=strike[1],
    params={"command_name": "motion", "std": strike[2], "window_s": strike[3]})
  R["cross_launch"] = RewardTermCfg(func=cross_launch, weight=12.0, params={"command_name": "motion", "duration_s": 0.3})
  R["cross_delivery"] = RewardTermCfg(
    func=cross_delivery, weight=12.0, params={"command_name": "motion", "std_d": 3.0, "std_t": 0.4, "duration_s": 0.3})
  R["cross_delivery_precise"] = RewardTermCfg(
    func=cross_delivery, weight=16.0, params={"command_name": "motion", "std_d": 0.6, "std_t": 0.2, "duration_s": 0.3})
  if fall_penalty > 0:
    R["fall"] = RewardTermCfg(func=is_terminated, weight=-fall_penalty)
  if relax_after_s is not None:
    _relax(cfg, relax_after_s, 2.5)
  return cfg


def g1_keeper_save_env_cfg(play: bool = False, dive_from_s: float = 1.2, relax_scale: float = 3.0,
                           fall_penalty: float = 0.0, parry: tuple[float, float] | None = None,
                           **cmd_kw) -> ManagerBasedRlEnvCfg:
  """Buffon. dive_from_s: tracking terminations loosened (x3, back to x1 at the end) from the
  take-off of the dive; cmd_kw override KeeperSaveCommandCfg fields (save/face times, shots)."""
  from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg

  cfg = unitree_g1_flat_tracking_env_cfg(play=play)
  _ball_env(cfg, "ball_save_hand", ARM_BODIES)
  # a dive and a lying keeper touch the ground with many links at once: keeper1 crashed on
  # "nefc overflow - please increase njmax to 332" (tracking default 250) -> NaN observations
  cfg.sim.nconmax = 90
  cfg.sim.njmax = 600
  # keeper1b still produced a NaN physics state in a few envs (no overflow): reset those envs
  # (rewards are already nan_to_num'ed; the observations were not)
  from mjlab.envs.mdp.terminations import nan_detection
  from mjlab.managers.termination_manager import TerminationTermCfg

  cfg.terminations["nan"] = TerminationTermCfg(func=nan_detection)
  old = cfg.commands["motion"]
  fields = {k: getattr(old, k) for k in old.__dataclass_fields__}
  cfg.commands["motion"] = KeeperSaveCommandCfg(**{**fields, **cmd_kw})  # cmd_kw may override motion fields
  R = cfg.rewards
  R["save_touch"] = RewardTermCfg(func=mdp.kick_foot_contact, weight=8.0, params={"command_name": "motion"})
  R["hand_ball_proximity"] = RewardTermCfg(
    func=mdp.kick_foot_ball_proximity, weight=8.0, params={"command_name": "motion", "std": 0.3, "window_s": 0.25})
  R["deflect"] = RewardTermCfg(func=keeper_deflect, weight=15.0,
                               params={"command_name": "motion", "std": 0.5, "duration_s": 0.4})
  R["conceded"] = RewardTermCfg(func=keeper_conceded, weight=-2.0, params={"command_name": "motion"})
  if parry is not None:  # (weight, v_des): send the save toward cfg.parry_target_pitch
    R["parry"] = RewardTermCfg(func=keeper_parry, weight=parry[0],
                               params={"command_name": "motion", "v_des": parry[1], "side_std": 3.0, "duration_s": 0.3})
  _relax(cfg, dive_from_s, relax_scale)
  if fall_penalty > 0:  # with the dive's terminations loosened, this mostly punishes losing the run-up
    from mjlab.envs.mdp.rewards import is_terminated

    R["fall"] = RewardTermCfg(func=is_terminated, weight=-fall_penalty)
  return cfg
