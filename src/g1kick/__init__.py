"""Registers the Stage 3 kick-with-ball task with mjlab. Import before mjlab's train/play."""

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner

from .env_cfg import g1_kick_ball_env_cfg

TASK_ID = "G1-Kick-Ball-Flat"
LANDING_TASK_ID = "G1-Kick-Ball-Landing-Flat"  # + fall penalty, for kick -> landing -> get-up


def _rl_cfg():
  cfg = unitree_g1_tracking_ppo_runner_cfg()
  cfg.experiment_name = "g1_kick_ball"
  return cfg


register_mjlab_task(
  task_id=TASK_ID,
  env_cfg=g1_kick_ball_env_cfg(),
  play_env_cfg=g1_kick_ball_env_cfg(play=True),
  rl_cfg=_rl_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id=LANDING_TASK_ID,
  env_cfg=g1_kick_ball_env_cfg(fall_penalty=200.0),
  play_env_cfg=g1_kick_ball_env_cfg(play=True, fall_penalty=200.0),
  rl_cfg=_rl_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)
