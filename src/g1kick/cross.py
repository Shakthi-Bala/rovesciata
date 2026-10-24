"""Carvajal's cross: the G1 tracks his crossing motion (UEFA close-up replay) and must deliver the
ball onto the bicycle-kick strike point.

The ball rests on the grass where the reference kicking foot strikes it (the low foot at its
fastest). After the strike, a ballistic prediction of the ball's flight is compared with the
delivery target: `cross_dist` metres along the swing direction, at the kicker's contact height,
arriving after about `flight_time` seconds - the same kind of cross the bicycle-kick policy was
trained on (8-12 m, 1.0-1.3 s, from its front-right), so the two policies can be chained.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.tasks.tracking.mdp.commands import MotionCommand

from . import mdp
from .mdp import KickBallMotionCommand, KickBallMotionCommandCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class CrossBallMotionCommand(KickBallMotionCommand):
  cfg: CrossBallMotionCommandCfg

  def __init__(self, cfg: CrossBallMotionCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    dt = env.step_dt
    # Ground kick: kicking foot = the foot with the highest horizontal speed while low.
    foot_ids = [self.robot.body_names.index(n) for n in cfg.foot_body_names]
    p = self.motion._body_pos_w[:, foot_ids]  # [T, 2, 3]
    v = torch.zeros_like(p)
    v[1:-1] = (p[2:] - p[:-2]) / (2 * dt)
    speed = v[..., :2].norm(dim=-1) * (p[..., 2] < cfg.max_strike_height)
    k = int(torch.argmax(speed.max(dim=0).values))
    self.kick_body_name = cfg.foot_body_names[k]
    self.kick_body_idx = foot_ids[k]
    self.contact_step = int(torch.argmax(speed[:, k]))
    self.t_contact = self.contact_step * dt
    swing = v[self.contact_step, k].clone()
    swing[2] = 0.0
    self.swing_dir = swing / swing.norm().clamp(min=1e-6)
    foot = p[self.contact_step, k]
    self.ball_rest = foot + self.swing_dir * cfg.ball_ahead
    self.ball_rest[2] = cfg.ball_radius
    self.contact_point_m = self.ball_rest.clone()
    # delivery target: swing direction rotated by target_az_deg (left positive), at strike height
    c, s = math.cos(math.radians(cfg.target_az_deg)), math.sin(math.radians(cfg.target_az_deg))
    d = torch.zeros(3, device=self.device)
    d[0] = c * self.swing_dir[0] - s * self.swing_dir[1]
    d[1] = s * self.swing_dir[0] + c * self.swing_dir[1]
    self.target_dir = d
    self.target_m = self.ball_rest + d * cfg.cross_dist_m
    self.target_m[2] = cfg.target_height
    n = self.num_envs
    self.metrics["cross_miss"] = torch.zeros(n, device=self.device)
    self.metrics["cross_time"] = torch.zeros(n, device=self.device)
    print(f"[CrossBallMotionCommand] kick foot {self.kick_body_name}, strike step {self.contact_step} "
          f"({self.t_contact:.3f} s, foot speed {float(speed[self.contact_step, k]):.2f} m/s), ball at "
          f"{self.ball_rest.tolist()}, target {self.target_m.tolist()}")

  def _sample_cross(self, env_ids: torch.Tensor) -> None:
    pass  # the ball rests on the grass; the robot launches it

  def _write_ball(self, env_ids: torch.Tensor) -> None:
    """The ball is out of play (parked) except from `spawn_lead_s` before the strike until the
    end of the strike window: resting on the grass during the jog-in, it was kicked away by
    the approaching feet before the strike (cross2: 0 % strikes)."""
    origin = self._env.scene.env_origins[env_ids]
    pos = self.ball_rest[None] + origin
    k = self.time_steps[env_ids]  # integer steps: float times skipped the 1-step spawn window (cross6)
    win = int(round(self.cfg.contact_window_s / self._env.step_dt))
    out = (k < self._spawn_step()) | (k > self.contact_step + win)
    park = origin + torch.tensor([30.0, 30.0, self.cfg.ball_radius], device=self.device)
    pos = torch.where(out[:, None], park, pos)
    quat = torch.zeros(len(env_ids), 4, device=self.device)
    quat[:, 0] = 1.0
    state = torch.cat([pos, quat, torch.zeros(len(env_ids), 6, device=self.device)], dim=-1)
    self.ball.write_root_state_to_sim(state, env_ids=env_ids)
    self.kicked[env_ids] = False

  def _update_command(self, env_ids: torch.Tensor | None = None):
    super()._update_command(env_ids)
    # place the ball at its rest spot when the motion reaches spawn time (once per pass)
    ids = torch.nonzero(self.time_steps == self._spawn_step()).flatten()
    if len(ids):
      self._write_ball(ids)

  def _spawn_step(self) -> int:
    return self.contact_step - int(round(self.cfg.spawn_lead_s / self._env.step_dt))

  def predict_delivery(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Closest approach of the ballistic ball path to the target: (distance [m], time [s])."""
    p0 = self.ball.data.root_link_pos_w - self._env.scene.env_origins
    v0 = self.ball.data.root_link_lin_vel_w
    t = torch.linspace(0.0, 3.0, 121, device=self.device)  # 25 ms grid
    path = p0[:, None] + v0[:, None] * t[None, :, None] + 0.5 * self.g * t[None, :, None] ** 2
    d = (path - self.target_m).norm(dim=-1)
    i = d.argmin(dim=1)
    return d.gather(1, i[:, None])[:, 0], t[i]

  def _update_metrics(self):
    MotionCommand._update_metrics(self)
    self.kicked |= self.foot_ball_contact() & self.in_contact_window()
    self.metrics["kick_contact"] = self.kicked.float()
    miss, tt = self.predict_delivery()
    after = self.kicked & (self.motion_time() > self.t_contact + 0.04)
    self.metrics["cross_miss"] = torch.where(after, miss, torch.zeros_like(miss))
    self.metrics["cross_time"] = torch.where(after, tt + (self.motion_time() - self.t_contact), torch.zeros_like(tt))


@dataclass(kw_only=True)
class CrossBallMotionCommandCfg(KickBallMotionCommandCfg):
  max_strike_height: float = 0.3
  spawn_lead_s: float = 0.12  # ball appears at rest this long before the strike
  ball_ahead: float = 0.0  # ball centre ahead of the foot along the swing at the strike frame
  cross_dist_m: float = 9.0  # bicycle-kick training crosses: 8-12 m
  target_az_deg: float = 0.0
  target_height: float = 1.93  # ball height at the bicycle-kick contact
  flight_time_s: float = 1.15  # bicycle-kick training crosses: 1.0-1.3 s
  goal_name: str = "none"

  def build(self, env: ManagerBasedRlEnv) -> CrossBallMotionCommand:
    return CrossBallMotionCommand(self, env)


def cross_delivery(env: ManagerBasedRlEnv, command_name: str, std_d: float, std_t: float,
                   duration_s: float) -> torch.Tensor:
  """Right after the strike: exp(-(miss/std_d)^2) * exp(-(arrival - flight_time)^2/std_t^2), with
  miss = closest approach of the predicted flight to the delivery target."""
  cmd: CrossBallMotionCommand = env.command_manager.get_term(command_name)
  t = cmd.motion_time()
  active = cmd.kicked & (t > cmd.t_contact + 0.04) & (t <= cmd.t_contact + duration_s)
  miss, tt = cmd.predict_delivery()
  arrive = tt + (t - cmd.t_contact)
  r = torch.exp(-(miss / std_d) ** 2) * torch.exp(-((arrive - cmd.cfg.flight_time_s) / std_t) ** 2)
  return torch.where(active, r, torch.zeros_like(r))


def cross_launch(env: ManagerBasedRlEnv, command_name: str, duration_s: float) -> torch.Tensor:
  """Dense shaping for the cross: right after the strike, ball speed toward the target
  (horizontal, capped at what an on-target cross needs) and upward speed (lift)."""
  cmd: CrossBallMotionCommand = env.command_manager.get_term(command_name)
  t = cmd.motion_time()
  active = cmd.kicked & (t > cmd.t_contact + 0.02) & (t <= cmd.t_contact + duration_s)
  T = cmd.cfg.flight_time_s
  v = cmd.ball.data.root_link_lin_vel_w
  vh_des = cmd.cfg.cross_dist_m / T
  vz_des = (cmd.cfg.target_height - cmd.cfg.ball_radius + 4.905 * T**2) / T
  along = (v[:, :2] * cmd.target_dir[None, :2]).sum(-1).clamp(min=0.0, max=vh_des) / vh_des
  lift = v[:, 2].clamp(min=0.0, max=vz_des) / vz_des
  r = 0.6 * along + 0.4 * lift
  return torch.where(active, r, torch.zeros_like(r))


def g1_cross_ball_env_cfg(play: bool = False, fall_penalty: float = 200.0,
                          relax_after_s: float | None = 2.6, target_az_deg: float = 0.0,
                          **cmd_kw) -> ManagerBasedRlEnvCfg:
  """relax_after_s: loosen the tracking terminations from just before the strike (x2.5, back to x1
  at the motion end) so the follow-through -> recovery to standing can be practised. cmd_kw override
  CrossBallMotionCommandCfg fields (e.g. a ground pass: target_height, cross_dist_m, flight_time_s)."""
  from mjlab.entity import EntityCfg
  from mjlab.envs.mdp.rewards import is_terminated
  from mjlab.sensor import ContactMatch, ContactSensorCfg
  from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
  from mjlab.tasks.tracking.mdp import MotionCommandCfg
  from mjlab.utils.noise import UniformNoiseCfg as Unoise

  from .env_cfg import ball_spec

  cfg = unitree_g1_flat_tracking_env_cfg(play=play)
  cfg.scene.entities["ball"] = EntityCfg(spec_fn=ball_spec)
  feet_vs_ball = ContactSensorCfg(
    name="ball_kick_foot",
    primary=ContactMatch(mode="body", pattern=("left_ankle_roll_link", "right_ankle_roll_link"), entity="robot"),
    secondary=ContactMatch(mode="geom", pattern="ball_geom", entity="ball"),
    fields=("found",), reduce="none", num_slots=1,
  )
  cfg.scene.sensors = tuple(cfg.scene.sensors or ()) + (feet_vs_ball,)
  cfg.sim.nconmax = 45
  old = cfg.commands["motion"]
  assert isinstance(old, MotionCommandCfg)
  fields = {k: getattr(old, k) for k in old.__dataclass_fields__}
  cfg.commands["motion"] = CrossBallMotionCommandCfg(**fields, contact_window_s=0.1, target_az_deg=target_az_deg, **cmd_kw)
  actor = cfg.observations["actor"].terms
  actor["ball_pos_b"] = ObservationTermCfg(func=mdp.ball_pos_b, params={"command_name": "motion"},
                                           noise=Unoise(n_min=-0.03, n_max=0.03))
  actor["ball_vel_b"] = ObservationTermCfg(func=mdp.ball_vel_b, params={"command_name": "motion"},
                                           noise=Unoise(n_min=-0.2, n_max=0.2))
  critic = cfg.observations["critic"].terms
  critic["ball_pos_b"] = ObservationTermCfg(func=mdp.ball_pos_b, params={"command_name": "motion"})
  critic["ball_vel_b"] = ObservationTermCfg(func=mdp.ball_vel_b, params={"command_name": "motion"})
  critic["time_to_contact"] = ObservationTermCfg(func=mdp.time_to_contact, params={"command_name": "motion"})
  cfg.rewards["kick_foot_contact"] = RewardTermCfg(func=mdp.kick_foot_contact, weight=5.0,
                                                   params={"command_name": "motion"})
  cfg.rewards["kick_foot_ball_proximity"] = RewardTermCfg(
    func=mdp.kick_foot_ball_proximity, weight=6.0, params={"command_name": "motion", "std": 0.25, "window_s": 0.2})
  cfg.rewards["cross_launch"] = RewardTermCfg(func=cross_launch, weight=12.0,
                                              params={"command_name": "motion", "duration_s": 0.3})
  cfg.rewards["cross_delivery"] = RewardTermCfg(
    func=cross_delivery, weight=12.0,
    params={"command_name": "motion", "std_d": 3.0, "std_t": 0.4, "duration_s": 0.3})
  # precise delivery on top of the coarse basin: the kicker can only absorb small misses (cross5:
  # median 0.77 m, which needed ~1.3 m run-up corrections - too much inside a 0.88 s run-up)
  cfg.rewards["cross_delivery_precise"] = RewardTermCfg(
    func=cross_delivery, weight=16.0,
    params={"command_name": "motion", "std_d": 0.6, "std_t": 0.2, "duration_s": 0.3})
  if fall_penalty > 0:
    cfg.rewards["fall"] = RewardTermCfg(func=is_terminated, weight=-fall_penalty)
  if relax_after_s is not None:
    terms = cfg.terminations
    relax = {"command_name": "motion", "relax_from_s": relax_after_s, "relax_scale": 2.5}
    terms["anchor_pos"].func = mdp.relaxed_anchor_pos_z
    terms["anchor_pos"].params = {**relax, "threshold": terms["anchor_pos"].params["threshold"]}
    terms["anchor_ori"].func = mdp.relaxed_anchor_ori
    terms["anchor_ori"].params = {**relax, "threshold": terms["anchor_ori"].params["threshold"]}
    p = terms["ee_body_pos"].params
    terms["ee_body_pos"].func = mdp.relaxed_body_pos_z
    terms["ee_body_pos"].params = {**relax, "threshold": p["threshold"], "body_names": p["body_names"]}
  return cfg
