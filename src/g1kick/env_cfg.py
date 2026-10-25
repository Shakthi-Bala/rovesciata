"""Stage 3 task: G1 tracks the bicycle-kick reference AND strikes a crossed ball toward goal.

= mjlab's BeyondMimic G1 tracking config + a ball entity, ball-aware motion command,
ball observations (appended LAST so a Stage 2 policy can be widened with zero weights,
see tools/expand_checkpoint.py), and kick rewards on top of the unchanged tracking rewards.
"""

import math

import mujoco

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from . import mdp

GOAL_BIT = 4  # goal frame/net collide with the ball only (not floor or robot)
BALL_RADIUS = 0.11  # FIFA size 5: 68-70 cm circumference
BALL_MASS = 0.43


def ball_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name="ball")
  body.add_freejoint(name="ball_joint")
  body.add_geom(
    name="ball_geom",
    type=mujoco.mjtGeom.mjGEOM_SPHERE,
    size=(BALL_RADIUS, 0, 0),
    mass=BALL_MASS,
    friction=(0.6, 0.005, 0.015),  # rolling 0.015 -> ~0.8 m/s^2 on grass (was 1e-4: rolled forever)
    condim=6,  # rolling friction
    # Direct stiffness/damping, restitution ~0.75 (drop test). priority=1 makes these the
    # contact params for every ball contact; the old mixed solref=(0.01, 0.4) gave e=0.14,
    # a dead ball that capped shot speed.
    solref=(-20000.0, -26.0),
    priority=1,
    contype=1 | GOAL_BIT,
    conaffinity=1 | GOAL_BIT,
    rgba=(0.95, 0.95, 0.95, 1.0),
  )
  # Thin hollow shell: I = 2/3 m r^2
  body.mass = BALL_MASS
  body.inertia = (2 / 3 * BALL_MASS * BALL_RADIUS**2,) * 3
  body.explicitinertial = True
  return spec


def goal_spec(half_width: float = 3.66, height: float = 2.44, depth: float = 2.0) -> mujoco.MjSpec:
  """Goal frame (posts, crossbar, back frame, net) that collides with the ball only (GOAL_BIT).
  Free joint + gravity compensation so the motion command can place it per env; very heavy so
  ball impacts don't move it."""
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name="goal")
  body.add_freejoint(name="goal_joint")
  body.gravcomp = 1.0
  white, net = (0.97, 0.97, 0.97, 1.0), (0.9, 0.9, 0.9, 0.18)
  r = 0.06

  def bar(name, a, b, rgba=white, radius=r):
    body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=(*a, *b), size=(radius, 0, 0),
                  rgba=rgba, contype=GOAL_BIT, conaffinity=GOAL_BIT, mass=2000.0)

  w, h, d = half_width, height, depth
  bar("post_l", (0, -w, 0), (0, -w, h)); bar("post_r", (0, w, 0), (0, w, h)); bar("crossbar", (0, -w, h), (0, w, h))
  for sgn, nm in ((-1, "l"), (1, "r")):  # side frame
    bar(f"top_{nm}", (0, sgn * w, h), (d, sgn * w, 0.6 * h), radius=0.03)
    bar(f"back_{nm}", (d, sgn * w, 0), (d, sgn * w, 0.6 * h), radius=0.03)
  bar("back_top", (d, -w, 0.6 * h), (d, w, 0.6 * h), radius=0.03)
  # Nets: soft, heavily damped contact (priority 2 overrides the ball's bouncy params; a 15 m/s
  # shot comes back at ~1 m/s instead of 11 m/s). Boxes are 0.3 m thick, growing outward from the
  # inner face, so a fast ball can't tunnel through.
  net_kw = dict(rgba=net, contype=GOAL_BIT, conaffinity=GOAL_BIT, mass=2000.0, priority=2, solref=(-2000.0, -120.0))
  t = 0.15  # half-thickness
  body.add_geom(name="net_back", type=mujoco.mjtGeom.mjGEOM_BOX, pos=(d + t, 0, 0.3 * h), size=(t, w, 0.3 * h),
                **net_kw)
  slope = math.atan2(0.4 * h, d)  # roof net: crossbar (0, h) down to the back frame (d, 0.6 h)
  body.add_geom(name="net_top", type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=(d / 2 + t * math.sin(slope), 0, 0.8 * h + t * math.cos(slope)),
                size=(math.hypot(d, 0.4 * h) / 2, w, t),
                quat=(math.cos(slope / 2), 0, math.sin(slope / 2), 0), **net_kw)  # (euler= is ignored)
  for sgn, nm in ((-1, "l"), (1, "r")):  # side nets
    body.add_geom(name=f"net_{nm}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=(d / 2, sgn * (w + t), 0.4 * h),
                  size=(d / 2, t, 0.4 * h), **net_kw)
  return spec


GUARDED_JOINTS = ("left_hip_yaw_joint", "right_hip_yaw_joint", "left_hip_roll_joint", "right_hip_roll_joint")


def g1_kick_ball_env_cfg(play: bool = False, fall_penalty: float = 0.0,
                         getup_bias_prob: float = 0.0, joint_guard: bool = False,
                         relax_after_landing_s: float | None = None,
                         cross_file: str | None = None, cross_file_prob: float = 0.8,
                         adaptive_runup: bool = False, cross_from_deg: float = 60.0) -> ManagerBasedRlEnvCfg:
  """fall_penalty > 0 adds a one-time -fall_penalty reward on early termination. Without it the
  big kick rewards make falling during the landing nearly free (the next episode often starts
  with a fresh kick), so the landing was never learned."""
  cfg = unitree_g1_flat_tracking_env_cfg(play=play)
  cfg.scene.entities["ball"] = EntityCfg(spec_fn=ball_spec)
  cfg.scene.entities["goal"] = EntityCfg(spec_fn=goal_spec)

  feet_vs_ball = ContactSensorCfg(
    name="ball_kick_foot",
    primary=ContactMatch(mode="body", pattern=("left_ankle_roll_link", "right_ankle_roll_link"),
                         entity="robot"),
    secondary=ContactMatch(mode="geom", pattern="ball_geom", entity="ball"),
    fields=("found",),
    reduce="none",
    num_slots=1,
  )
  upper_vs_ball = ContactSensorCfg(
    name="ball_upper_body",
    primary=ContactMatch(mode="body", pattern=r".*(pelvis|torso|shoulder|elbow|wrist|hand|head).*",
                         entity="robot"),
    secondary=ContactMatch(mode="geom", pattern="ball_geom", entity="ball"),
    fields=("found",),
    reduce="none",
    num_slots=1,
  )
  cfg.scene.sensors = tuple(cfg.scene.sensors or ()) + (feet_vs_ball, upper_vs_ball)
  cfg.sim.nconmax = 45  # + ball/ground and ball/robot contacts

  # Swap in the ball-aware motion command (same tracking fields).
  old = cfg.commands["motion"]
  assert isinstance(old, MotionCommandCfg)
  fields = {k: getattr(old, k) for k in old.__dataclass_fields__}
  cfg.commands["motion"] = mdp.KickBallMotionCommandCfg(**fields, contact_window_s=0.15,
                                                        getup_bias_prob=getup_bias_prob,
                                                        cross_file=cross_file, cross_file_prob=cross_file_prob,
                                                        cross_reposition=not adaptive_runup,
                                                        adaptive_runup=adaptive_runup,
                                                        cross_from_deg=cross_from_deg)

  # Observations: ball terms appended at the END (checkpoint widening relies on it).
  actor = cfg.observations["actor"].terms
  actor["ball_pos_b"] = ObservationTermCfg(func=mdp.ball_pos_b, params={"command_name": "motion"},
                                           noise=Unoise(n_min=-0.03, n_max=0.03))
  actor["ball_vel_b"] = ObservationTermCfg(func=mdp.ball_vel_b, params={"command_name": "motion"},
                                           noise=Unoise(n_min=-0.2, n_max=0.2))
  critic = cfg.observations["critic"].terms
  critic["ball_pos_b"] = ObservationTermCfg(func=mdp.ball_pos_b, params={"command_name": "motion"})
  critic["ball_vel_b"] = ObservationTermCfg(func=mdp.ball_vel_b, params={"command_name": "motion"})
  critic["time_to_contact"] = ObservationTermCfg(func=mdp.time_to_contact,
                                                 params={"command_name": "motion"})

  # Kick rewards on top of the (unchanged) tracking rewards; tracking terms sum to ~6/step.
  cfg.rewards["kick_foot_contact"] = RewardTermCfg(
    func=mdp.kick_foot_contact, weight=5.0, params={"command_name": "motion"})
  cfg.rewards["kick_foot_ball_proximity"] = RewardTermCfg(
    func=mdp.kick_foot_ball_proximity, weight=2.0,
    params={"command_name": "motion", "std": 0.15, "window_s": 0.2})
  # Aimed + hard shots (replaced the plain "ball speed toward goal" term of runs 1-4).
  cfg.rewards["shot_on_target"] = RewardTermCfg(
    func=mdp.shot_on_target, weight=2.0,
    params={"command_name": "motion", "std": 1.5, "duration_s": 0.4})
  cfg.rewards["shot_power_on_target"] = RewardTermCfg(
    func=mdp.shot_power_on_target, weight=6.0,
    params={"command_name": "motion", "std": 1.5, "target_speed": 20.0, "duration_s": 0.4})
  if fall_penalty > 0:
    from mjlab.envs.mdp.rewards import is_terminated

    cfg.rewards["fall"] = RewardTermCfg(func=is_terminated, weight=-fall_penalty)
  cfg.rewards["ball_upper_body"] = RewardTermCfg(
    func=mdp.ball_body_contact, weight=-1.0, params={"sensor_name": "ball_upper_body"})
  if joint_guard:  # see mdp.joint_deviation_deadband_l2: stops the leg-twisting reward hack
    from mjlab.managers.termination_manager import TerminationTermCfg

    cfg.rewards["hip_guard"] = RewardTermCfg(
      func=mdp.joint_deviation_deadband_l2, weight=-10.0,
      params={"command_name": "motion", "joint_names": GUARDED_JOINTS, "deadband": 0.3})
    cfg.terminations["hip_guard"] = TerminationTermCfg(
      func=mdp.bad_joint_deviation,
      params={"command_name": "motion", "joint_names": GUARDED_JOINTS, "threshold": 1.0})
  if adaptive_runup:
    cfg.rewards["runup_follow"] = RewardTermCfg(func=mdp.runup_follow, weight=3.0,
                                                params={"command_name": "motion", "std": 1.0})
    if not play:
      cfg.commands["motion"].runup_shift_scale = (0.3, 1.0)
  if relax_after_landing_s is not None:  # see mdp.relaxed_anchor_pos_z: get-up from own landing pose
    terms = cfg.terminations
    relax = {"command_name": "motion", "relax_from_s": relax_after_landing_s, "relax_scale": 3.0}
    terms["anchor_pos"].func = mdp.relaxed_anchor_pos_z
    terms["anchor_pos"].params = {**relax, "threshold": terms["anchor_pos"].params["threshold"]}
    terms["anchor_ori"].func = mdp.relaxed_anchor_ori
    terms["anchor_ori"].params = {**relax, "threshold": terms["anchor_ori"].params["threshold"]}
    p = terms["ee_body_pos"].params
    terms["ee_body_pos"].func = mdp.relaxed_body_pos_z
    terms["ee_body_pos"].params = {**relax, "threshold": p["threshold"], "body_names": p["body_names"]}
  return cfg
